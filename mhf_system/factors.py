"""
Factor engine: computes all 18+ factors from state machine components.
All factors are spread-normalized and multi-scale.

Factor groups:
  F1-F3:   Persistence / Pressure
  F4-F7:   Absorption / Depletion
  F8-F11:  Event Intensity / Acceleration
  F12-F14: Motif Pattern
  F15-F18: Resiliency / Regime
"""
import math
from dataclasses import dataclass, field
from typing import Dict

from .config import FACTOR_CFG, TICK_SIZE
from .state_machine import (
    QuoteState, QuoteTransition, TradeAccumulator,
    AbsorptionTracker, MotifTracker, MultiScaleEMA, EMAAccumulator,
)

# ─────────────────────────────────────────────
# Factor snapshot (single evaluation)
# ─────────────────────────────────────────────

FACTOR_NAMES = [
    # F1: Microprice Persistence (3 scales + accel + confirm)
    "mp_persist_fast", "mp_persist_mid", "mp_persist_slow",
    "mp_accel", "mp_confirm",
    # F2: Queue Tilt Persistence
    "qtilt_fast", "qtilt_mid", "qtilt_slow",
    "qtilt_accel", "qtilt_confirm",
    # F3: Signed Quote State
    "signed_qs_fast", "signed_qs_mid", "signed_qs_slow",
    # F4: Ask Depletion
    "ask_depletion",
    # F5: Bid Depletion
    "bid_depletion",
    # F6: Refresh Imbalance
    "refresh_imb_fast", "refresh_imb_mid", "refresh_imb_slow",
    # F7: Absorption vs Exhaustion
    "exh_buy", "exh_sell",
    # F8: Buy/Sell Intensity
    "flow_imb_fast", "flow_imb_mid", "flow_imb_slow",
    "count_imb_fast", "count_imb_mid", "count_imb_slow",
    # F9: Quote Revision Intensity
    "qrev_up_fast", "qrev_down_fast",
    "qrev_spread_widen_fast", "qrev_spread_tighten_fast",
    # F10: Trade-to-Quote Ratio
    "tq_ratio_fast",
    # F11: Gap Surprise
    "gap_trade_surprise", "gap_quote_surprise",
    # F12: Buy Follow-through Motif
    "motif_buy_ft",
    # F13: Buy Failure Motif
    "motif_buy_fail",
    # F14: Motif Net Score
    "motif_net_buy", "motif_net_sell",
    # F15: Tight Spread Fraction
    "tight_spread_frac",
    # F16: Vol-over-Spread
    "vol_over_spread",
    # F17: Same-Side Failure Rate
    "buy_fail_rate",
    # F18: Time Since Last Price Move
    "time_since_price_move_ms",
    # F19: Intraday Fraction (0 at open, 1 at close)
    "intraday_frac",
    # F20: Session Drift (cumulative mid change from open, in ticks)
    "session_drift_ticks",
    # F21: Realized Volatility (30s scale, in ticks)
    "realized_vol_30s",
    # F22: Spread EMA Ratio (current spread / 30s EMA of spread)
    "spread_ema_ratio",
    # ── Interaction features (cross-terms of base factors) ──
    # Group A: Regime × Signal
    "ix_mp_x_vol",          # mp_persist_fast × realized_vol_30s
    "ix_mp_x_intraday",     # mp_persist_fast × intraday_frac
    "ix_flow_x_spread",     # flow_imb_fast × spread_ema_ratio
    "ix_qtilt_x_drift",     # qtilt_fast × session_drift_ticks
    # Group B: Signal × Signal
    "ix_mp_x_flow",         # mp_persist_fast × flow_imb_fast
    "ix_depletion_imb",     # ask_depletion - bid_depletion
    "ix_mp_x_tight",        # mp_persist_fast × tight_spread_frac
    "ix_flow_x_vol",        # flow_imb_fast × realized_vol_30s
]

NUM_FACTORS = len(FACTOR_NAMES)


class FactorEngine:
    """
    Computes all factors from state machine components.
    Call on_quote() for quote events and on_trade() for trade events,
    then compute() to get the factor vector at a decision event.
    """

    def __init__(self, tick_size: float = TICK_SIZE):
        self.tick_size = tick_size
        cfg = FACTOR_CFG

        # F1: Microprice Persistence
        self.mp_persist = MultiScaleEMA(cfg.ema_fast_ms, cfg.ema_mid_ms, cfg.ema_slow_ms)

        # F2: Queue Tilt Persistence
        self.qtilt = MultiScaleEMA(cfg.ema_fast_ms, cfg.ema_mid_ms, cfg.ema_slow_ms)

        # F3: Signed Quote State
        self.signed_qs = MultiScaleEMA(cfg.ema_fast_ms, cfg.ema_mid_ms, cfg.ema_slow_ms)

        # F6: Refresh Imbalance
        self.refresh_bid = MultiScaleEMA(cfg.ema_fast_ms, cfg.ema_mid_ms, cfg.ema_slow_ms)
        self.refresh_ask = MultiScaleEMA(cfg.ema_fast_ms, cfg.ema_mid_ms, cfg.ema_slow_ms)

        # F9: Quote Revision Intensity
        self.qrev_up = EMAAccumulator(cfg.ema_fast_ms)
        self.qrev_down = EMAAccumulator(cfg.ema_fast_ms)
        self.qrev_spread_widen = EMAAccumulator(cfg.ema_fast_ms)
        self.qrev_spread_tighten = EMAAccumulator(cfg.ema_fast_ms)
        self.quote_event_intensity = EMAAccumulator(cfg.ema_fast_ms)

        # F11: Gap surprise baselines
        self._trade_gap_ema = EMAAccumulator(5000.0)  # 5s baseline
        self._trade_gap_var = EMAAccumulator(5000.0)
        self._quote_gap_ema = EMAAccumulator(5000.0)
        self._quote_gap_var = EMAAccumulator(5000.0)
        self._last_quote_ns: int = 0
        self._last_trade_ns: int = 0

        # F15: Tight Spread Fraction
        self._tight_spread_count = EMAAccumulator(3000.0)
        self._total_quote_count = EMAAccumulator(3000.0)

        # F16: Vol-over-Spread
        self._quote_move_sq = EMAAccumulator(2000.0)

        # F17: Same-side failure — buy bursts that didn't move ask
        self._buy_burst_count = EMAAccumulator(5000.0)
        self._buy_fail_count = EMAAccumulator(5000.0)

        # F18: Time Since Last Price Move
        self._last_price_move_ns: int = 0

        # Prev spread for vol-over-spread
        self._prev_mid: float = 0.0

        # F19-F22: Regime context
        self._day_start_ns: int = 0
        self._open_mid: float = 0.0
        self._realized_vol_30s = EMAAccumulator(30000.0)  # 30s half-life
        self._spread_ema = EMAAccumulator(30000.0)        # 30s half-life

    def on_quote(self, qs: QuoteState, qt: QuoteTransition, ts_ns: int):
        """Update all quote-driven factor accumulators."""
        spread_ticks = max(qs.spread / self.tick_size, 1.0)

        # F1: Microprice Persistence
        self.mp_persist.update(qs.mp_disp, ts_ns)

        # F2: Queue Tilt (only when spread == 1 tick)
        if abs(qs.spread - self.tick_size) < self.tick_size * 0.5:
            tilt = math.log((qs.bid_sz + 1) / (qs.ask_sz + 1))
            self.qtilt.update(tilt, ts_ns)

        # F3: Signed Quote State score
        score = 0.0
        if qt.bid_up: score += 1.0
        if qt.ask_up: score += 1.0
        if qt.bid_down: score -= 1.0
        if qt.ask_down: score -= 1.0
        if qt.bid_refresh: score += 0.5
        if qt.ask_refresh: score -= 0.5
        if qt.bid_deplete: score -= 0.3
        if qt.ask_deplete: score += 0.3
        self.signed_qs.add_impulse(score, ts_ns)

        # F6: Refresh Imbalance
        if qt.bid_refresh:
            self.refresh_bid.add_impulse(float(qt.bid_refresh_sz), ts_ns)
        if qt.ask_refresh:
            self.refresh_ask.add_impulse(float(qt.ask_refresh_sz), ts_ns)

        # F9: Quote Revision Intensity
        if qt.bid_up or qt.ask_up:
            self.qrev_up.add_impulse(1.0, ts_ns)
        if qt.bid_down or qt.ask_down:
            self.qrev_down.add_impulse(1.0, ts_ns)

        prev_spread = qs.prev_ask_px - qs.prev_bid_px if qs.prev_ask_px > 0 else qs.spread
        if qs.spread > prev_spread + self.tick_size * 0.5:
            self.qrev_spread_widen.add_impulse(1.0, ts_ns)
        elif qs.spread < prev_spread - self.tick_size * 0.5:
            self.qrev_spread_tighten.add_impulse(1.0, ts_ns)

        self.quote_event_intensity.add_impulse(1.0, ts_ns)

        # F11: Quote gap surprise
        if self._last_quote_ns > 0:
            gap_ms = (ts_ns - self._last_quote_ns) / 1e6
            prev_mean = self._quote_gap_ema.value
            self._quote_gap_ema.update(gap_ms, ts_ns)
            diff = gap_ms - prev_mean
            self._quote_gap_var.update(diff * diff, ts_ns)
        self._last_quote_ns = ts_ns

        # F15: Tight Spread
        self._total_quote_count.add_impulse(1.0, ts_ns)
        if abs(qs.spread - self.tick_size) < self.tick_size * 0.5:
            self._tight_spread_count.add_impulse(1.0, ts_ns)

        # F16: Vol-over-Spread (realized quote move)
        if self._prev_mid > 0:
            dm = qs.mid - self._prev_mid
            self._quote_move_sq.update(dm * dm, ts_ns)
            self._realized_vol_30s.update(dm * dm, ts_ns)  # F21: 30s scale
        self._prev_mid = qs.mid

        # F19-F22: Regime context tracking
        if self._day_start_ns == 0:
            self._day_start_ns = ts_ns
            self._open_mid = qs.mid
        if qs.spread > 0:
            self._spread_ema.update(qs.spread, ts_ns)

        # F17: Track buy burst results
        if qt.ask_up:
            # Ask moved up — not a failure
            pass
        # Track whether buy pressure failed to move ask
        # This is evaluated in compute() using absorption tracker

        # F18: Time Since Last Price Move
        if qt.bid_up or qt.bid_down or qt.ask_up or qt.ask_down:
            self._last_price_move_ns = ts_ns

    def on_trade(self, sign: int, size: int, ts_ns: int):
        """Update trade-driven accumulators."""
        # F11: Trade gap surprise
        if self._last_trade_ns > 0:
            gap_ms = (ts_ns - self._last_trade_ns) / 1e6
            prev_mean = self._trade_gap_ema.value
            self._trade_gap_ema.update(gap_ms, ts_ns)
            diff = gap_ms - prev_mean
            self._trade_gap_var.update(diff * diff, ts_ns)
        self._last_trade_ns = ts_ns

    def compute(
        self,
        qs: QuoteState,
        trade_acc: TradeAccumulator,
        absorb: AbsorptionTracker,
        motif: MotifTracker,
        ts_ns: int,
    ) -> Dict[str, float]:
        """Compute all factors and return as dict."""
        spread_ticks = max(qs.spread / self.tick_size, 1.0)
        factors = {}

        # ─── F1: Microprice Persistence ───
        f, m, s = self.mp_persist.values(ts_ns)
        factors["mp_persist_fast"] = f
        factors["mp_persist_mid"] = m
        factors["mp_persist_slow"] = s
        factors["mp_accel"] = f - m
        factors["mp_confirm"] = 1.0 if (
            (f > 0 and m > 0 and s > 0) or (f < 0 and m < 0 and s < 0)
        ) else 0.0

        # ─── F2: Queue Tilt Persistence ───
        f2, m2, s2 = self.qtilt.values(ts_ns)
        factors["qtilt_fast"] = f2
        factors["qtilt_mid"] = m2
        factors["qtilt_slow"] = s2
        factors["qtilt_accel"] = f2 - m2
        factors["qtilt_confirm"] = 1.0 if (
            (f2 > 0 and m2 > 0 and s2 > 0) or (f2 < 0 and m2 < 0 and s2 < 0)
        ) else 0.0

        # ─── F3: Signed Quote State ───
        sq_f, sq_m, sq_s = self.signed_qs.values(ts_ns)
        factors["signed_qs_fast"] = sq_f / spread_ticks
        factors["signed_qs_mid"] = sq_m / spread_ticks
        factors["signed_qs_slow"] = sq_s / spread_ticks

        # ─── F4: Ask Depletion ───
        factors["ask_depletion"] = absorb.ask_depletion()

        # ─── F5: Bid Depletion ───
        factors["bid_depletion"] = absorb.bid_depletion()

        # ─── F6: Refresh Imbalance ───
        rb_f, rb_m, rb_s = self.refresh_bid.values(ts_ns)
        ra_f, ra_m, ra_s = self.refresh_ask.values(ts_ns)
        factors["refresh_imb_fast"] = rb_f - ra_f
        factors["refresh_imb_mid"] = rb_m - ra_m
        factors["refresh_imb_slow"] = rb_s - ra_s

        # ─── F7: Absorption vs Exhaustion ───
        factors["exh_buy"] = absorb.ask_exhaustion_ratio()
        factors["exh_sell"] = absorb.bid_exhaustion_ratio()

        # ─── F8: Buy/Sell Intensity ───
        bv_f, bv_m, bv_s = trade_acc.buy_vol.values(ts_ns)
        sv_f, sv_m, sv_s = trade_acc.sell_vol.values(ts_ns)
        bc_f, bc_m, bc_s = trade_acc.buy_count.values(ts_ns)
        sc_f, sc_m, sc_s = trade_acc.sell_count.values(ts_ns)

        eps = 1e-9
        factors["flow_imb_fast"] = (bv_f - sv_f) / (bv_f + sv_f + eps)
        factors["flow_imb_mid"] = (bv_m - sv_m) / (bv_m + sv_m + eps)
        factors["flow_imb_slow"] = (bv_s - sv_s) / (bv_s + sv_s + eps)
        factors["count_imb_fast"] = (bc_f - sc_f) / (bc_f + sc_f + eps)
        factors["count_imb_mid"] = (bc_m - sc_m) / (bc_m + sc_m + eps)
        factors["count_imb_slow"] = (bc_s - sc_s) / (bc_s + sc_s + eps)

        # ─── F9: Quote Revision Intensity ───
        factors["qrev_up_fast"] = self.qrev_up.get_decayed(ts_ns)
        factors["qrev_down_fast"] = self.qrev_down.get_decayed(ts_ns)
        factors["qrev_spread_widen_fast"] = self.qrev_spread_widen.get_decayed(ts_ns)
        factors["qrev_spread_tighten_fast"] = self.qrev_spread_tighten.get_decayed(ts_ns)

        # ─── F10: Trade-to-Quote Ratio ───
        trade_intensity = bc_f + sc_f
        quote_intensity = self.quote_event_intensity.get_decayed(ts_ns) + eps
        factors["tq_ratio_fast"] = trade_intensity / quote_intensity

        # ─── F11: Gap Surprise ───
        trade_gap_std = max(math.sqrt(max(self._trade_gap_var.value, 0)), eps)
        quote_gap_std = max(math.sqrt(max(self._quote_gap_var.value, 0)), eps)
        if self._last_trade_ns > 0 and trade_acc.last_trade_ns > 0:
            current_trade_gap = (ts_ns - trade_acc.last_trade_ns) / 1e6
            factors["gap_trade_surprise"] = (
                (current_trade_gap - self._trade_gap_ema.value) / trade_gap_std
            )
        else:
            factors["gap_trade_surprise"] = 0.0

        if self._last_quote_ns > 0:
            current_quote_gap = (ts_ns - self._last_quote_ns) / 1e6
            factors["gap_quote_surprise"] = (
                (current_quote_gap - self._quote_gap_ema.value) / quote_gap_std
            )
        else:
            factors["gap_quote_surprise"] = 0.0

        # ─── F12-F14: Motif Scores ───
        factors["motif_buy_ft"] = motif.buy_followthrough_score(ts_ns) / spread_ticks
        factors["motif_buy_fail"] = motif.buy_failure_score(ts_ns) / spread_ticks
        factors["motif_net_buy"] = motif.motif_net_buy(ts_ns) / spread_ticks
        factors["motif_net_sell"] = motif.motif_net_sell(ts_ns) / spread_ticks

        # ─── F15: Tight Spread Fraction ───
        tc = self._tight_spread_count.get_decayed(ts_ns)
        tq = self._total_quote_count.get_decayed(ts_ns) + eps
        factors["tight_spread_frac"] = tc / tq

        # ─── F16: Vol-over-Spread ───
        realized_vol = math.sqrt(max(self._quote_move_sq.value, 0))
        factors["vol_over_spread"] = realized_vol / max(qs.spread, self.tick_size)

        # ─── F17: Same-Side Failure Rate ───
        bb = self._buy_burst_count.get_decayed(ts_ns)
        bf = self._buy_fail_count.get_decayed(ts_ns)
        factors["buy_fail_rate"] = bf / (bb + eps)

        # ─── F18: Time Since Last Price Move ───
        if self._last_price_move_ns > 0:
            factors["time_since_price_move_ms"] = (ts_ns - self._last_price_move_ns) / 1e6
        else:
            factors["time_since_price_move_ms"] = 10000.0  # large default

        # ─── F19: Intraday Fraction ───
        MARKET_DURATION_NS = 23400.0 * 1e9  # 6.5h
        day_elapsed = ts_ns - self._day_start_ns if self._day_start_ns > 0 else 0
        factors["intraday_frac"] = min(1.0, max(0.0, day_elapsed / MARKET_DURATION_NS))

        # ─── F20: Session Drift ───
        if self._open_mid > 0:
            factors["session_drift_ticks"] = (qs.mid - self._open_mid) / self.tick_size
        else:
            factors["session_drift_ticks"] = 0.0

        # ─── F21: Realized Volatility (30s scale) ───
        factors["realized_vol_30s"] = math.sqrt(max(self._realized_vol_30s.value, 0)) / self.tick_size

        # ─── F22: Spread EMA Ratio ───
        spread_avg = self._spread_ema.value
        factors["spread_ema_ratio"] = qs.spread / max(spread_avg, self.tick_size)

        # ─── Interaction features ───
        _mp_fast = factors["mp_persist_fast"]
        _flow_fast = factors["flow_imb_fast"]
        _vol30s = factors["realized_vol_30s"]

        factors["ix_mp_x_vol"] = _mp_fast * _vol30s
        factors["ix_mp_x_intraday"] = _mp_fast * factors["intraday_frac"]
        factors["ix_flow_x_spread"] = _flow_fast * factors["spread_ema_ratio"]
        factors["ix_qtilt_x_drift"] = factors["qtilt_fast"] * factors["session_drift_ticks"]
        factors["ix_mp_x_flow"] = _mp_fast * _flow_fast
        factors["ix_depletion_imb"] = factors["ask_depletion"] - factors["bid_depletion"]
        factors["ix_mp_x_tight"] = _mp_fast * factors["tight_spread_frac"]
        factors["ix_flow_x_vol"] = _flow_fast * _vol30s

        return factors

    def reset(self):
        """Reset all accumulators for a new day."""
        self.mp_persist.reset()
        self.qtilt.reset()
        self.signed_qs.reset()
        self.refresh_bid.reset()
        self.refresh_ask.reset()
        self.qrev_up.reset()
        self.qrev_down.reset()
        self.qrev_spread_widen.reset()
        self.qrev_spread_tighten.reset()
        self.quote_event_intensity.reset()
        self._trade_gap_ema.reset()
        self._trade_gap_var.reset()
        self._quote_gap_ema.reset()
        self._quote_gap_var.reset()
        self._last_quote_ns = 0
        self._last_trade_ns = 0
        self._tight_spread_count.reset()
        self._total_quote_count.reset()
        self._quote_move_sq.reset()
        self._buy_burst_count.reset()
        self._buy_fail_count.reset()
        self._last_price_move_ns = 0
        self._prev_mid = 0.0
        self._day_start_ns = 0
        self._open_mid = 0.0
        self._realized_vol_30s.reset()
        self._spread_ema.reset()


def winsorize(val: float, lo: float = -5.0, hi: float = 5.0) -> float:
    return max(lo, min(hi, val))


def robust_zscore(val: float, median: float, mad: float) -> float:
    if mad < 1e-12:
        return 0.0
    return (val - median) / (mad * 1.4826)
