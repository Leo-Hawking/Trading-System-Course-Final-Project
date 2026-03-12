"""
Risk management module.
Lightweight kill-switches and position limits for the MHF system.
"""
import time
import datetime
from dataclasses import dataclass, field
from collections import deque
from typing import Optional

from .config import RISK_CFG, TICK_SIZE


@dataclass
class Position:
    """Current position state."""
    side: int = 0          # +1 long, -1 short, 0 flat
    size: int = 0
    entry_price: float = 0.0
    entry_time_ns: int = 0
    tp_price: float = 0.0
    sl_price: float = 0.0


class RiskManager:
    """
    Enforces:
    - Max 1 position per symbol per direction at a time
    - Max position size
    - Max trades per minute
    - Consecutive loss limit
    - Spread gating
    - Open/close regime blackout
    - Daily loss limit
    """

    def __init__(self):
        self.position = Position()
        self._trade_times: deque = deque()  # recent trade timestamps (ns)
        self._consecutive_losses: int = 0
        self._daily_pnl_ticks: float = 0.0
        self._symbol_halted: bool = False
        self._last_flatten_ns: int = 0

    def can_open(
        self,
        side: int,
        spread: float,
        ts_ns: int,
        regime: str = "mid",
    ) -> tuple[bool, str]:
        """Check if we can open a new position. Returns (allowed, reason)."""
        if self._symbol_halted:
            return False, "symbol_halted"

        if self.position.side != 0:
            return False, "already_positioned"

        # Spread check
        spread_ticks = spread / TICK_SIZE
        if spread_ticks > RISK_CFG.max_spread_to_trade:
            return False, f"spread_too_wide({spread_ticks:.1f})"

        # Regime blackout
        if regime == "early":
            return False, "early_regime_blackout"
        if regime == "late":
            return False, "late_regime_blackout"

        # Trade frequency
        self._clean_trade_times(ts_ns)
        if len(self._trade_times) >= RISK_CFG.max_trades_per_minute:
            return False, "rate_limit"

        # Consecutive losses
        if self._consecutive_losses >= RISK_CFG.max_consecutive_losses:
            return False, f"consecutive_losses({self._consecutive_losses})"

        # Daily loss limit
        if self._daily_pnl_ticks <= -RISK_CFG.max_daily_loss_ticks:
            return False, f"daily_loss_limit({self._daily_pnl_ticks:.1f})"

        return True, "ok"

    def open_position(self, side: int, size: int, price: float, ts_ns: int,
                      tp_ticks: float, sl_ticks: float,
                      bid_px: float = 0.0, ask_px: float = 0.0):
        """Record a new position. SL is PnL-based: sl_ticks = max acceptable loss in ticks."""
        self.position.side = side
        self.position.size = min(size, RISK_CFG.max_position_per_symbol)
        self.position.entry_price = price
        self.position.entry_time_ns = ts_ns
        if side > 0:
            # Long: buy at ask (price), TP/SL both relative to entry cost
            self.position.tp_price = price + tp_ticks * TICK_SIZE
            self.position.sl_price = price - sl_ticks * TICK_SIZE
        else:
            # Short: sell at bid (price), TP/SL both relative to entry cost
            self.position.tp_price = price - tp_ticks * TICK_SIZE
            self.position.sl_price = price + sl_ticks * TICK_SIZE
        self._trade_times.append(ts_ns)

    def close_position(self, exit_price: float, ts_ns: int) -> float:
        """Close position, return PnL in ticks."""
        if self.position.side == 0:
            return 0.0
        if self.position.side > 0:
            pnl_ticks = (exit_price - self.position.entry_price) / TICK_SIZE
        else:
            pnl_ticks = (self.position.entry_price - exit_price) / TICK_SIZE

        self._daily_pnl_ticks += pnl_ticks
        if pnl_ticks < 0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0

        self.position = Position()
        self._last_flatten_ns = ts_ns
        self._trade_times.append(ts_ns)
        return pnl_ticks

    def should_flatten(self, ts_ns: int, current_bid: float, current_ask: float,
                       spread: float, signal_side: int = 0) -> tuple[bool, str]:
        """Check if current position should be flattened."""
        if self.position.side == 0:
            return False, "no_position"

        pos = self.position

        # TP hit
        if pos.side > 0 and current_bid >= pos.tp_price:
            return True, "tp_hit"
        if pos.side < 0 and current_ask <= pos.tp_price:
            return True, "tp_hit"

        # SL hit
        if pos.side > 0 and current_bid <= pos.sl_price:
            return True, "sl_hit"
        if pos.side < 0 and current_ask >= pos.sl_price:
            return True, "sl_hit"

        # Timeout
        from .config import EXEC_CFG
        hold_ns = int(EXEC_CFG.max_hold_s * 1e9)
        if ts_ns - pos.entry_time_ns > hold_ns:
            return True, "timeout"

        # Signal reversal
        if signal_side != 0 and signal_side == -pos.side:
            return True, "signal_reversal"

        # Spread widening
        spread_ticks = spread / TICK_SIZE
        if spread_ticks > RISK_CFG.max_spread_to_trade * 1.5:
            return True, "spread_widened"

        return False, "hold"

    def cooldown_ok(self, ts_ns: int) -> bool:
        from .config import EXEC_CFG
        cooldown_ns = int(EXEC_CFG.cooldown_s * 1e9)
        return (ts_ns - self._last_flatten_ns) >= cooldown_ns

    def reset_daily(self):
        """Reset daily counters."""
        self.position = Position()
        self._trade_times.clear()
        self._consecutive_losses = 0
        self._daily_pnl_ticks = 0.0
        self._symbol_halted = False
        self._last_flatten_ns = 0

    def _clean_trade_times(self, ts_ns: int):
        """Remove trade times older than 1 minute."""
        cutoff = ts_ns - 60_000_000_000  # 60s in ns
        while self._trade_times and self._trade_times[0] < cutoff:
            self._trade_times.popleft()
