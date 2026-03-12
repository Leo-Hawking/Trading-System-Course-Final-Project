"""
Paper trading system via Alpaca WebSocket + Trading API.
Event-driven, uses same state machine and factor engine as backtest.
"""
import asyncio
import json
import time
import logging
import signal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import websockets

from .config import (
    APCA_API_KEY_ID, APCA_API_SECRET_KEY,
    APCA_BASE_URL, APCA_STREAM_URL, JOURNAL_DIR,
    SYMBOL, TICK_SIZE, EXEC_CFG, RISK_CFG,
    MARKET_OPEN_H, MARKET_OPEN_M, MARKET_CLOSE_H, MARKET_CLOSE_M,
    EARLY_REGIME_MINUTES, LATE_REGIME_MINUTES,
    APCA_FIX_HOST, APCA_FIX_PORT, APCA_FIX_TARGET,
)
from .state_machine import (
    QuoteState, QuoteTransition, TradeAccumulator,
    AbsorptionTracker, MotifTracker, DecisionDetector,
)
from .factors import FactorEngine
from .model import DualHeadModel, compute_edge
from .risk import RiskManager
from .fix_client import AlpacaFIXClient

logger = logging.getLogger("paper_trader")


# ─────────────────────────────────────────────
# Alpaca REST helpers
# ─────────────────────────────────────────────

class AlpacaREST:
    """Minimal Alpaca Trading API wrapper for paper trading."""

    def __init__(self, key_id: str = APCA_API_KEY_ID,
                 secret_key: str = APCA_API_SECRET_KEY,
                 base_url: str = APCA_BASE_URL):
        self.base_url = base_url
        self.headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _check_response(r: requests.Response) -> None:
        """Raise with context on 403/429, otherwise standard raise_for_status."""
        if r.status_code == 403:
            logger.error(f"HTTP 403 Forbidden: {r.url} — {r.text[:300]}")
            raise requests.HTTPError(f"403 Forbidden: {r.text[:300]}", response=r)
        if r.status_code == 429:
            retry_after = r.headers.get("Retry-After", "?")
            logger.warning(f"HTTP 429 Rate Limited (retry-after={retry_after}): {r.url}")
            raise requests.HTTPError(f"429 Rate Limited (retry-after={retry_after})", response=r)
        r.raise_for_status()

    def get_account(self) -> dict:
        r = requests.get(f"{self.base_url}/v2/account", headers=self.headers)
        self._check_response(r)
        return r.json()

    def get_positions(self) -> list:
        r = requests.get(f"{self.base_url}/v2/positions", headers=self.headers)
        self._check_response(r)
        return r.json()

    def submit_order(self, symbol: str, qty: int, side: str,
                     order_type: str = "limit", limit_price: float = None,
                     time_in_force: str = "ioc") -> dict:
        """Submit order. side: 'buy' or 'sell'."""
        body = {
            "symbol": symbol,
            "qty": str(qty),
            "side": side,
            "type": order_type,
            "time_in_force": time_in_force,
        }
        if limit_price is not None:
            body["limit_price"] = f"{limit_price:.2f}"
        r = requests.post(f"{self.base_url}/v2/orders", headers=self.headers,
                          json=body)
        self._check_response(r)
        return r.json()

    def cancel_all_orders(self) -> list:
        r = requests.delete(f"{self.base_url}/v2/orders", headers=self.headers)
        self._check_response(r)
        return r.json()

    def get_order(self, order_id: str) -> dict:
        """Get order status by ID."""
        r = requests.get(f"{self.base_url}/v2/orders/{order_id}",
                         headers=self.headers)
        self._check_response(r)
        return r.json()

    def get_position_for_symbol(self, symbol: str) -> Optional[dict]:
        """Get current position for a symbol, or None if flat."""
        try:
            r = requests.get(f"{self.base_url}/v2/positions/{symbol}",
                             headers=self.headers)
            if r.status_code == 404:
                return None  # no position
            self._check_response(r)
            return r.json()
        except Exception:
            return None

    def close_position(self, symbol: str) -> dict:
        r = requests.delete(f"{self.base_url}/v2/positions/{symbol}",
                            headers=self.headers)
        self._check_response(r)
        return r.json()


# ─────────────────────────────────────────────
# Journal writer (append-only ndjson)
# ─────────────────────────────────────────────

class JournalWriter:
    """Writes raw events to append-only ndjson files for later replay."""

    def __init__(self, journal_dir: Path = JOURNAL_DIR):
        self.journal_dir = journal_dir
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        self._quote_file = open(journal_dir / f"raw_quotes_{today}.ndjson", "a")
        self._trade_file = open(journal_dir / f"raw_trades_{today}.ndjson", "a")
        self._order_file = open(journal_dir / f"orders_{today}.ndjson", "a")

    def write_quote(self, data: dict):
        self._quote_file.write(json.dumps(data) + "\n")
        self._quote_file.flush()

    def write_trade(self, data: dict):
        self._trade_file.write(json.dumps(data) + "\n")
        self._trade_file.flush()

    def write_order(self, data: dict):
        self._order_file.write(json.dumps(data) + "\n")
        self._order_file.flush()

    def close(self):
        self._quote_file.close()
        self._trade_file.close()
        self._order_file.close()


# ─────────────────────────────────────────────
# Paper Trader
# ─────────────────────────────────────────────

class PaperTrader:
    """
    Live paper trading via Alpaca WebSocket.

    Flow:
    1. Connect to WebSocket, subscribe to quotes + trades for SYMBOL
    2. On each event: update state machine → compute factors at decision events
    3. On signal: submit aggressive entry via REST, track position
    4. Manage exit via TP/SL/timeout logic
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        symbol: str = SYMBOL,
        tick_size: float = TICK_SIZE,
    ):
        self.symbol = symbol
        self.tick_size = tick_size
        self.api = AlpacaREST()
        self.journal = JournalWriter()

        # FIX client for order routing (lower latency than REST)
        self.fix = AlpacaFIXClient(
            host=APCA_FIX_HOST,
            port=APCA_FIX_PORT,
            sender_comp_id=APCA_API_KEY_ID,
            target_comp_id=APCA_FIX_TARGET,
            password=APCA_API_SECRET_KEY,
        )

        # State machine components
        self.qs = QuoteState()
        self.qt = QuoteTransition()
        self.ta = TradeAccumulator()
        self.absorb = AbsorptionTracker()
        self.motif = MotifTracker()
        self.detector = DecisionDetector()
        self.fengine = FactorEngine(tick_size)
        self.risk = RiskManager()

        # Model
        self.model = DualHeadModel()
        if model_path and Path(model_path).exists():
            self.model.load(model_path)
            logger.info(f"Loaded model from {model_path}")

        self._running = False
        self._current_signal = 0

        # Order tracking: pending orders awaiting fill confirmation
        self._pending_entry_order_id: Optional[str] = None
        self._pending_exit_order_id: Optional[str] = None
        self._pending_exit_reason: str = ""
        self._exit_attempts: int = 0
        self._max_exit_retries: int = 3
        self._reconcile_interval_s: float = 10.0
        self._last_reconcile: float = 0.0

        # Diagnostic counters
        self._n_quotes = 0
        self._n_trades = 0
        self._n_decisions = 0
        self._n_signals = 0
        self._n_filtered = 0
        self._last_heartbeat = 0.0
        self._heartbeat_interval = 30.0  # seconds

    async def run(self):
        """Main event loop — connect to WebSocket and process events."""
        self._running = True
        logger.info(f"Starting paper trader for {self.symbol}")

        # Verify account
        try:
            acct = self.api.get_account()
            logger.info(f"Account status: {acct.get('status')}, "
                        f"equity: ${acct.get('equity')}")
        except Exception as e:
            logger.error(f"Failed to connect to Alpaca: {e}")
            return

        # Connect FIX session for order routing
        try:
            await self.fix.connect()
            logger.info("FIX session established for order routing")
        except Exception as e:
            logger.error(f"FIX connection failed: {e} — falling back to REST")

        while self._running:
            try:
                await self._ws_loop()
            except websockets.exceptions.ConnectionClosed as e:
                logger.warning(f"WebSocket disconnected: {e}. Reconnecting...")
                await asyncio.sleep(2)
            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                await asyncio.sleep(5)

    async def _ws_loop(self):
        """Single WebSocket connection lifecycle."""
        logger.info(f"Connecting to {APCA_STREAM_URL}")

        async with websockets.connect(APCA_STREAM_URL) as ws:
            # Authenticate
            auth_msg = {
                "action": "auth",
                "key": APCA_API_KEY_ID,
                "secret": APCA_API_SECRET_KEY,
            }
            await ws.send(json.dumps(auth_msg))
            resp = await ws.recv()
            logger.info(f"Auth response: {resp}")

            # Subscribe to quotes + trades
            sub_msg = {
                "action": "subscribe",
                "quotes": [self.symbol],
                "trades": [self.symbol],
            }
            await ws.send(json.dumps(sub_msg))
            resp = await ws.recv()
            logger.info(f"Subscribe response: {resp}")

            logger.info("Listening for events...")
            self._last_heartbeat = time.time()

            async for raw_msg in ws:
                if not self._running:
                    break
                try:
                    messages = json.loads(raw_msg)
                    if isinstance(messages, list):
                        for msg in messages:
                            await self._handle_message(msg)
                    else:
                        await self._handle_message(messages)
                    # Log first data receive once
                    if self._n_quotes == 1:
                        logger.info(f"First quote received — data stream is live.")
                except json.JSONDecodeError:
                    logger.warning(f"Bad JSON: {raw_msg[:200]}")
                except Exception as e:
                    logger.error(f"Error processing message: {e}", exc_info=True)

    async def _handle_message(self, msg: dict):
        """Route and process a single WebSocket message."""
        msg_type = msg.get("T", "")

        if msg_type == "q":  # Quote
            await self._on_quote(msg)
        elif msg_type == "t":  # Trade
            await self._on_trade(msg)
        elif msg_type in ("success", "subscription", "error"):
            logger.info(f"Control message: {msg}")
        else:
            pass  # Ignore other message types

    def _maybe_heartbeat(self):
        """Print periodic diagnostic heartbeat and trigger reconciliation."""
        now = time.time()
        if now - self._last_heartbeat >= self._heartbeat_interval:
            self._last_heartbeat = now
            bid = f"{self.qs.bid_px:.2f}" if self.qs.bid_px > 0 else "?"
            ask = f"{self.qs.ask_px:.2f}" if self.qs.ask_px > 0 else "?"
            pos_side = self.risk.position.side
            pos_str = {0: "flat", 1: "LONG", -1: "SHORT"}.get(pos_side, "?")
            logger.info(
                f"[HEARTBEAT] quotes={self._n_quotes} trades={self._n_trades} "
                f"decisions={self._n_decisions} signals={self._n_signals} "
                f"filtered={self._n_filtered} | "
                f"BBO={bid}/{ask} spread={self.qs.spread:.3f} | "
                f"pos={pos_str}"
            )
            # Fire-and-forget reconciliation (async called from sync context)
            asyncio.ensure_future(self._maybe_reconcile())

    async def _on_quote(self, msg: dict):
        """Process a quote event."""
        self.journal.write_quote(msg)
        self._n_quotes += 1

        ts_str = msg.get("t", "")
        bp = msg.get("bp", 0.0)
        ap = msg.get("ap", 0.0)
        bs = msg.get("bs", 0)
        ask_s = msg.get("as", 0)

        if bp <= 0 or ap <= 0 or ap <= bp or bs <= 0 or ask_s <= 0:
            return

        ts_ns = self._parse_ts(ts_str)
        self.qs.update(bp, bs, ap, ask_s, ts_ns, self.tick_size)
        self.qt.classify(self.qs, self.tick_size)
        self.absorb.on_quote(self.qs, self.tick_size)
        self.motif.push_from_quote(self.qt, ts_ns)
        self.fengine.on_quote(self.qs, self.qt, ts_ns)

        await self._check_exit(ts_ns)
        await self._check_eod_flatten(ts_ns)
        await self._check_decision(ts_ns)
        self._maybe_heartbeat()

    async def _on_trade(self, msg: dict):
        """Process a trade event."""
        self.journal.write_trade(msg)
        self._n_trades += 1

        ts_str = msg.get("t", "")
        price = msg.get("p", 0.0)
        size = msg.get("s", 0)

        if price <= 0 or size <= 0:
            return

        # Sign the trade
        sign = 0
        if self.qs.ask_px > 0:
            if price >= self.qs.ask_px:
                sign = 1
            elif price <= self.qs.bid_px:
                sign = -1
            elif self.qs.mid > 0:
                sign = 1 if price > self.qs.mid else (-1 if price < self.qs.mid else 0)

        ts_ns = self._parse_ts(ts_str)
        self.ta.on_trade(price, size, sign, ts_ns)
        self.absorb.on_trade(sign, size)
        self.motif.push_from_trade(sign, ts_ns)
        self.fengine.on_trade(sign, size, ts_ns)

        await self._check_exit(ts_ns)

    async def _check_exit(self, ts_ns: int):
        """Check if current position should be closed."""
        if self.risk.position.side == 0:
            return

        should_exit, reason = self.risk.should_flatten(
            ts_ns, self.qs.bid_px, self.qs.ask_px,
            self.qs.spread, self._current_signal
        )
        if should_exit:
            await self._flatten(reason, ts_ns)

    async def _check_decision(self, ts_ns: int):
        """Check if we should evaluate a decision event."""
        motif_score = self.motif.motif_net_buy(ts_ns) - self.motif.motif_net_sell(ts_ns)
        if not self.detector.should_decide(self.qs, self.qt, self.ta, ts_ns, motif_score):
            return
        self.detector.mark_decided(ts_ns)
        self._n_decisions += 1

        if not self.model._fitted:
            return

        # Compute factors
        factors = self.fengine.compute(self.qs, self.ta, self.absorb, self.motif, ts_ns)
        p_long, p_short = self.model.predict_single(factors)
        opportunity, edge = compute_edge(p_long, p_short)

        # Edge-based entry: require both opportunity and directional edge
        if opportunity > EXEC_CFG.opportunity_threshold and edge > EXEC_CFG.edge_threshold:
            self._current_signal = 1
        elif opportunity > EXEC_CFG.opportunity_threshold and edge < -EXEC_CFG.edge_threshold:
            self._current_signal = -1
        else:
            self._current_signal = 0

        # Entry gates
        if self._current_signal == 0:
            return

        self._n_signals += 1

        if self.risk.position.side != 0:
            self._n_filtered += 1
            logger.debug(f"Signal filtered: already in position")
            return
        if not self.risk.cooldown_ok(ts_ns):
            self._n_filtered += 1
            logger.debug(f"Signal filtered: cooldown")
            return

        spread_ticks = self.qs.spread / self.tick_size
        if spread_ticks > RISK_CFG.max_spread_to_trade:
            self._n_filtered += 1
            logger.debug(f"Signal filtered: spread={spread_ticks:.1f} ticks > {RISK_CFG.max_spread_to_trade}")
            return

        tsfrac = factors.get("tight_spread_frac", 0)
        if tsfrac < EXEC_CFG.tight_spread_frac_min:
            self._n_filtered += 1
            logger.debug(f"Signal filtered: tight_spread_frac={tsfrac:.2f} < {EXEC_CFG.tight_spread_frac_min}")
            return

        vos = factors.get("vol_over_spread", 0)
        if vos < EXEC_CFG.vol_over_spread_min:
            self._n_filtered += 1
            logger.debug(f"Signal filtered: vol_over_spread={vos:.2f} < {EXEC_CFG.vol_over_spread_min}")
            return

        regime = self._current_regime(ts_ns)
        allowed, deny_reason = self.risk.can_open(
            self._current_signal, self.qs.spread, ts_ns, regime
        )
        if not allowed:
            self._n_filtered += 1
            logger.debug(f"Signal filtered: risk={deny_reason}")
            return

        logger.info(
            f"[SIGNAL] side={'LONG' if self._current_signal > 0 else 'SHORT'} "
            f"p_long={p_long:.3f} p_short={p_short:.3f} "
            f"opp={opportunity:.3f} edge={edge:.3f} "
            f"bid={self.qs.bid_px:.2f} ask={self.qs.ask_px:.2f}"
        )

        # Execute entry
        await self._enter(self._current_signal, ts_ns, p_long, p_short)

    async def _enter(self, side: int, ts_ns: int, p_long: float, p_short: float):
        """Submit aggressive entry order via FIX and await fill."""
        if side > 0:
            limit_px = self.qs.ask_px + self.tick_size  # marketable buy limit
            order_side = "buy"
            ref_price = self.qs.ask_px
        else:
            limit_px = self.qs.bid_px - self.tick_size  # marketable sell limit
            order_side = "sell"
            ref_price = self.qs.bid_px

        # Dynamic position sizing: use equity_fraction of account equity
        try:
            acct = self.api.get_account()
            equity = float(acct.get("equity", 0))
            if equity <= 0 or ref_price <= 0:
                logger.warning(f"Cannot size position: equity={equity}, price={ref_price}")
                return
            qty = int(EXEC_CFG.equity_fraction * equity / ref_price)
            if qty <= 0:
                logger.warning(f"Computed qty=0: equity={equity:.2f}, "
                               f"fraction={EXEC_CFG.equity_fraction}, price={ref_price:.2f}")
                return
            logger.info(f"Position sizing: equity=${equity:.2f} × "
                        f"{EXEC_CFG.equity_fraction:.0%} / ${ref_price:.2f} = {qty} shares")
        except Exception as e:
            logger.error(f"Failed to get account for position sizing: {e}")
            return

        try:
            filled_qty, avg_price = await self._submit_order_fix(
                order_side, qty, limit_px, "ioc",
            )

            self.journal.write_order({
                "action": "entry",
                "side": order_side,
                "qty": qty,
                "limit_price": limit_px,
                "ts_ns": ts_ns,
                "p_long": p_long,
                "p_short": p_short,
                "filled_qty": filled_qty,
                "avg_price": avg_price,
            })

            if filled_qty <= 0:
                logger.warning(f"Entry order NOT filled — staying flat")
                return

            if filled_qty < qty:
                logger.warning(f"Entry PARTIAL fill: {filled_qty}/{qty}")

            # Record position with ACTUAL fill
            entry_px = avg_price if avg_price > 0 else ref_price
            self.risk.open_position(
                side, filled_qty, entry_px, ts_ns,
                EXEC_CFG.tp_ticks, EXEC_CFG.sl_ticks,
                bid_px=self.qs.bid_px, ask_px=self.qs.ask_px,
            )
            logger.info(f"Position opened: side={side} qty={filled_qty} @ {entry_px:.2f}")

        except Exception as e:
            logger.error(f"Entry order failed: {e}")

    async def _flatten(self, reason: str, ts_ns: int):
        """Close current position with fill confirmation and retry logic."""
        pos = self.risk.position
        if pos.side == 0:
            return

        order_side = "sell" if pos.side > 0 else "buy"
        qty_to_close = abs(pos.size)  # always positive

        # All exits use aggressive IOC to ensure immediate execution
        if pos.side > 0:
            limit_px = self.qs.bid_px - self.tick_size
        else:
            limit_px = self.qs.ask_px + self.tick_size

        filled_total = 0
        for attempt in range(self._max_exit_retries):
            remaining = qty_to_close - filled_total
            if remaining <= 0:
                break

            try:
                filled_qty, _ = await self._submit_order_fix(
                    order_side, remaining, limit_px, "ioc",
                )
                logger.info(f"EXIT[{attempt+1}] {order_side.upper()} {self.symbol} "
                            f"qty={remaining} @ {limit_px:.2f} reason={reason} "
                            f"filled={filled_qty}")
                self.journal.write_order({
                    "action": "exit",
                    "attempt": attempt + 1,
                    "reason": reason,
                    "side": order_side,
                    "qty": remaining,
                    "limit_price": limit_px,
                    "ts_ns": ts_ns,
                    "filled_qty": filled_qty,
                })

                filled_total += filled_qty

                if filled_qty < remaining:
                    # Widen limit price for next attempt
                    if pos.side > 0:
                        limit_px -= self.tick_size
                    else:
                        limit_px += self.tick_size
                    logger.warning(f"Exit partial fill: {filled_qty}/{remaining}, "
                                   f"retrying with limit={limit_px:.2f}")
                    await asyncio.sleep(0.1)

            except Exception as e:
                logger.error(f"Exit order attempt {attempt+1} failed: {e}")
                break

        # If still not fully closed, use REST close_position as last resort
        if filled_total < qty_to_close:
            logger.warning(f"Exit incomplete ({filled_total}/{qty_to_close}), "
                           f"using REST close_position fallback")
            try:
                self.api.close_position(self.symbol)
                logger.info(f"Fallback close_position sent for {self.symbol}")
                await asyncio.sleep(0.5)
            except Exception as e2:
                logger.error(f"Fallback close also failed: {e2}")

        # Verify the position is actually closed on Alpaca before clearing
        # internal state. This prevents "think we're flat but actually not".
        actually_closed = False
        try:
            remaining_pos = self.api.get_position_for_symbol(self.symbol)
            if remaining_pos is None:
                actually_closed = True
            else:
                remaining_qty = abs(int(remaining_pos.get("qty", 0)))
                if remaining_qty == 0:
                    actually_closed = True
                else:
                    logger.error(
                        f"[FLATTEN] Alpaca STILL has position after exit attempts: "
                        f"qty={remaining_qty}. Internal state NOT cleared — "
                        f"reconciliation will retry."
                    )
        except Exception as e3:
            logger.warning(f"Post-flatten verification failed: {e3}")

        if actually_closed or filled_total >= qty_to_close:
            exit_px = self.qs.bid_px if pos.side > 0 else self.qs.ask_px
            pnl = self.risk.close_position(exit_px, ts_ns)
            logger.info(f"Position closed: PnL={pnl:.2f} ticks, reason={reason}, "
                         f"filled={filled_total}/{qty_to_close}")
        else:
            logger.error(
                f"Position NOT confirmed closed — keeping internal state. "
                f"Reconciliation will handle cleanup."
            )

    async def _submit_order_fix(
        self, side: str, qty: int, limit_price: float, tif: str = "ioc",
    ) -> tuple[int, float]:
        """
        Submit order via FIX and await fill. Falls back to REST if FIX is
        disconnected.  Returns (filled_qty, avg_price).
        """
        # FIX path — push-based fill via ExecutionReport
        if self.fix.connected:
            cl_ord_id, fill_future = await self.fix.submit_order(
                symbol=self.symbol,
                qty=qty,
                side=side,
                order_type="limit",
                limit_price=limit_price,
                time_in_force=tif,
            )
            logger.info(f"FIX ORDER {side.upper()} {self.symbol} "
                        f"qty={qty} @ {limit_price:.2f} cl_ord_id={cl_ord_id}")
            try:
                filled_qty, avg_price = await asyncio.wait_for(
                    fill_future, timeout=2.0,
                )
                return (filled_qty, avg_price)
            except asyncio.TimeoutError:
                logger.warning(f"FIX fill timeout for {cl_ord_id}, "
                               f"attempting cancel")
                try:
                    await self.fix.cancel_order(
                        cl_ord_id, self.symbol, side, qty,
                    )
                except Exception:
                    pass
                return (0, 0.0)

        # REST fallback — poll-based
        logger.warning("FIX not connected, falling back to REST for order")
        return await self._submit_order_rest(side, qty, limit_price, tif)

    async def _submit_order_rest(
        self, side: str, qty: int, limit_price: float, tif: str = "ioc",
    ) -> tuple[int, float]:
        """REST fallback: submit order and poll for fill."""
        order = self.api.submit_order(
            symbol=self.symbol,
            qty=qty,
            side=side,
            order_type="limit",
            limit_price=limit_price,
            time_in_force=tif,
        )
        order_id = order.get("id", "")
        logger.info(f"REST ORDER {side.upper()} {self.symbol} "
                    f"qty={qty} @ {limit_price:.2f} → {order.get('status')} "
                    f"id={order_id[:8]}")
        return await self._poll_order_fill(order_id)

    async def _poll_order_fill(self, order_id: str,
                               max_polls: int = 5,
                               interval_s: float = 0.2) -> tuple:
        """Poll Alpaca REST for order fill. Returns (filled_qty, avg_price).

        IOC orders settle almost instantly, so 5 polls × 0.2s = 1s is ample.
        """
        for _ in range(max_polls):
            try:
                order = self.api.get_order(order_id)
                status = order.get("status", "")
                filled_qty = int(order.get("filled_qty", 0))
                avg_price = float(order.get("filled_avg_price") or 0)

                if status in ("filled", "canceled", "expired", "rejected"):
                    return (filled_qty, avg_price)

                # Still pending — wait and retry
                await asyncio.sleep(interval_s)
            except Exception as e:
                logger.warning(f"_poll_order_fill error: {e}")
                await asyncio.sleep(interval_s)

        # Timed out — return whatever we last saw
        logger.warning(f"Order {order_id[:8]} poll timed out, assuming no fill")
        return (0, 0.0)

    async def _maybe_reconcile(self):
        """Periodically reconcile internal state with Alpaca positions."""
        now = time.time()
        if now - self._last_reconcile < self._reconcile_interval_s:
            return
        self._last_reconcile = now

        try:
            alpaca_pos = self.api.get_position_for_symbol(self.symbol)
        except Exception as e:
            logger.warning(f"Reconciliation check failed: {e}")
            return

        internal_side = self.risk.position.side
        internal_size = self.risk.position.size

        if alpaca_pos is None:
            # Alpaca is flat
            if internal_side != 0:
                logger.error(f"[RECONCILE] Internal has position (side={internal_side}, "
                             f"size={internal_size}) but Alpaca is FLAT — clearing internal")
                mid = self.qs.mid if self.qs.mid > 0 else 0
                self.risk.close_position(mid, int(time.time() * 1e9))
        else:
            # Alpaca has a position
            # NOTE: Alpaca returns signed qty (negative for short). Always use
            # abs() — our internal size is always positive, side encodes direction.
            alpaca_qty = abs(int(alpaca_pos.get("qty", 0)))
            alpaca_side_str = alpaca_pos.get("side", "")
            alpaca_side = 1 if alpaca_side_str == "long" else -1

            if internal_side == 0:
                logger.error(f"[RECONCILE] Alpaca has position ({alpaca_side_str} "
                             f"qty={alpaca_qty}) but internal is FLAT — "
                             f"force-closing Alpaca position")
                try:
                    self.api.close_position(self.symbol)
                except Exception as e2:
                    logger.error(f"[RECONCILE] Failed to close orphan position: {e2}")
            elif alpaca_side != internal_side or alpaca_qty != internal_size:
                logger.warning(f"[RECONCILE] Mismatch: internal side={internal_side} "
                               f"size={internal_size} vs Alpaca side={alpaca_side} "
                               f"qty={alpaca_qty} — syncing to Alpaca")
                # Trust Alpaca as source of truth
                self.risk.position.side = alpaca_side
                self.risk.position.size = alpaca_qty

    def stop(self):
        """Gracefully stop the trader."""
        self._running = False
        # Disconnect FIX session
        try:
            asyncio.ensure_future(self.fix.disconnect())
        except Exception:
            pass
        # Flatten any open position
        if self.risk.position.side != 0:
            try:
                self.api.close_position(self.symbol)
                logger.info(f"Shutdown: closed position for {self.symbol}")
            except Exception:
                pass
        try:
            self.api.cancel_all_orders()
            logger.info("Shutdown: cancelled all open orders")
        except Exception:
            pass
        self.journal.close()
        logger.info("Paper trader stopped.")

    @staticmethod
    def _current_regime(ts_ns: int) -> str:
        """Compute market regime from wall clock time (NY timezone)."""
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            from backports.zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts_ns / 1e9, tz=ZoneInfo("America/New_York"))
        market_open = dt.replace(hour=MARKET_OPEN_H, minute=MARKET_OPEN_M, second=0, microsecond=0)
        market_close = dt.replace(hour=MARKET_CLOSE_H, minute=MARKET_CLOSE_M, second=0, microsecond=0)
        if dt < market_open + timedelta(minutes=EARLY_REGIME_MINUTES):
            return "early"
        if dt > market_close - timedelta(minutes=LATE_REGIME_MINUTES):
            return "late"
        return "mid"

    async def _check_eod_flatten(self, ts_ns: int):
        """Flatten position near market close to avoid overnight exposure."""
        if self.risk.position.side == 0:
            return
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            from backports.zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts_ns / 1e9, tz=ZoneInfo("America/New_York"))
        market_close = dt.replace(hour=MARKET_CLOSE_H, minute=MARKET_CLOSE_M, second=0, microsecond=0)
        if dt >= market_close - timedelta(minutes=LATE_REGIME_MINUTES):
            logger.info(f"[EOD] Flattening position — approaching market close")
            await self._flatten("eod_flatten", ts_ns)

    @staticmethod
    def _parse_ts(ts_str: str) -> int:
        """Parse ISO timestamp to nanoseconds."""
        try:
            # Alpaca sends RFC3339: 2025-10-01T13:45:00.123456789Z
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1e9)
        except Exception:
            return int(time.time() * 1e9)
