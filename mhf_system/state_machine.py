"""
Event-driven state machine.
Maintains quote state, trade state, event clocks, and generates decision events.
All state is updated incrementally — no fixed-interval sampling.
"""
from dataclasses import dataclass, field
from typing import Optional
import math


@dataclass
class QuoteState:
    """Best-bid / best-ask snapshot."""
    bid_px: float = 0.0
    bid_sz: int = 0
    ask_px: float = 0.0
    ask_sz: int = 0
    spread: float = 0.0
    mid: float = 0.0
    microprice: float = 0.0
    mp_disp: float = 0.0       # (microprice - mid) / max(spread, tick)
    prev_bid_px: float = 0.0
    prev_bid_sz: int = 0
    prev_ask_px: float = 0.0
    prev_ask_sz: int = 0
    last_update_ns: int = 0

    def update(self, bid_px: float, bid_sz: int, ask_px: float, ask_sz: int,
               ts_ns: int, tick_size: float):
        self.prev_bid_px = self.bid_px
        self.prev_bid_sz = self.bid_sz
        self.prev_ask_px = self.ask_px
        self.prev_ask_sz = self.ask_sz

        self.bid_px = bid_px
        self.bid_sz = bid_sz
        self.ask_px = ask_px
        self.ask_sz = ask_sz
        self.spread = ask_px - bid_px
        self.mid = (bid_px + ask_px) / 2.0
        total_sz = bid_sz + ask_sz
        if total_sz > 0:
            self.microprice = (ask_px * bid_sz + bid_px * ask_sz) / total_sz
        else:
            self.microprice = self.mid
        denom = max(self.spread, tick_size)
        self.mp_disp = (self.microprice - self.mid) / denom if denom > 0 else 0.0
        self.last_update_ns = ts_ns


@dataclass
class QuoteTransition:
    """Discrete quote state change classification."""
    bid_up: bool = False
    bid_down: bool = False
    ask_up: bool = False
    ask_down: bool = False
    bid_refresh: bool = False    # bid_sz up, bid_px same
    bid_deplete: bool = False    # bid_sz down, bid_px same
    ask_refresh: bool = False    # ask_sz up, ask_px same
    ask_deplete: bool = False    # ask_sz down, ask_px same
    bid_refresh_sz: int = 0
    ask_refresh_sz: int = 0
    bid_deplete_sz: int = 0
    ask_deplete_sz: int = 0

    def classify(self, qs: QuoteState, tick_size: float):
        """Classify the latest quote update vs previous."""
        eps = tick_size * 0.5  # half-tick tolerance
        # Price moves
        self.bid_up = (qs.bid_px - qs.prev_bid_px) > eps
        self.bid_down = (qs.prev_bid_px - qs.bid_px) > eps
        self.ask_up = (qs.ask_px - qs.prev_ask_px) > eps
        self.ask_down = (qs.prev_ask_px - qs.ask_px) > eps

        # Size changes at same price
        bid_same = abs(qs.bid_px - qs.prev_bid_px) < eps
        ask_same = abs(qs.ask_px - qs.prev_ask_px) < eps

        self.bid_refresh = bid_same and (qs.bid_sz > qs.prev_bid_sz)
        self.bid_deplete = bid_same and (qs.bid_sz < qs.prev_bid_sz)
        self.ask_refresh = ask_same and (qs.ask_sz > qs.prev_ask_sz)
        self.ask_deplete = ask_same and (qs.ask_sz < qs.prev_ask_sz)

        self.bid_refresh_sz = max(0, qs.bid_sz - qs.prev_bid_sz) if self.bid_refresh else 0
        self.ask_refresh_sz = max(0, qs.ask_sz - qs.prev_ask_sz) if self.ask_refresh else 0
        self.bid_deplete_sz = max(0, qs.prev_bid_sz - qs.bid_sz) if self.bid_deplete else 0
        self.ask_deplete_sz = max(0, qs.prev_ask_sz - qs.ask_sz) if self.ask_deplete else 0


# ─────────────────────────────────────────────
# Exponential decay accumulator
# ─────────────────────────────────────────────

class EMAAccumulator:
    """
    Maintains exponential moving average updated at irregular timestamps.
    Uses exact decay: value *= exp(-dt / halflife).
    """
    __slots__ = ("halflife_ns", "value", "last_ns", "_decay_const")

    def __init__(self, halflife_ms: float):
        self.halflife_ns = halflife_ms * 1_000_000
        self.value = 0.0
        self.last_ns = 0
        self._decay_const = math.log(2) / self.halflife_ns if self.halflife_ns > 0 else 0

    def update(self, new_val: float, ts_ns: int):
        if self.last_ns > 0 and ts_ns > self.last_ns:
            dt = ts_ns - self.last_ns
            alpha = 1.0 - math.exp(-self._decay_const * dt)
            self.value = self.value + alpha * (new_val - self.value)
        else:
            self.value = new_val
        self.last_ns = ts_ns

    def add_impulse(self, impulse: float, ts_ns: int):
        """Decay current value, then add impulse."""
        if self.last_ns > 0 and ts_ns > self.last_ns:
            dt = ts_ns - self.last_ns
            self.value *= math.exp(-self._decay_const * dt)
        self.value += impulse
        self.last_ns = ts_ns

    def get_decayed(self, ts_ns: int) -> float:
        if self.last_ns > 0 and ts_ns > self.last_ns:
            dt = ts_ns - self.last_ns
            return self.value * math.exp(-self._decay_const * dt)
        return self.value

    def reset(self):
        self.value = 0.0
        self.last_ns = 0


class MultiScaleEMA:
    """Three-scale EMA: fast / mid / slow."""
    __slots__ = ("fast", "mid", "slow")

    def __init__(self, fast_ms: float = 250.0, mid_ms: float = 1000.0, slow_ms: float = 3000.0):
        self.fast = EMAAccumulator(fast_ms)
        self.mid = EMAAccumulator(mid_ms)
        self.slow = EMAAccumulator(slow_ms)

    def update(self, val: float, ts_ns: int):
        self.fast.update(val, ts_ns)
        self.mid.update(val, ts_ns)
        self.slow.update(val, ts_ns)

    def add_impulse(self, impulse: float, ts_ns: int):
        self.fast.add_impulse(impulse, ts_ns)
        self.mid.add_impulse(impulse, ts_ns)
        self.slow.add_impulse(impulse, ts_ns)

    def values(self, ts_ns: int) -> tuple:
        return (
            self.fast.get_decayed(ts_ns),
            self.mid.get_decayed(ts_ns),
            self.slow.get_decayed(ts_ns),
        )

    def reset(self):
        self.fast.reset()
        self.mid.reset()
        self.slow.reset()


# ─────────────────────────────────────────────
# Ring buffer for event-clock windows
# ─────────────────────────────────────────────

class RingBuffer:
    """Fixed-size ring buffer for recent event values."""
    __slots__ = ("_buf", "_ts", "_cap", "_idx", "_count")

    def __init__(self, capacity: int):
        self._cap = capacity
        self._buf = [0.0] * capacity
        self._ts = [0] * capacity
        self._idx = 0
        self._count = 0

    def push(self, val: float, ts_ns: int):
        self._buf[self._idx] = val
        self._ts[self._idx] = ts_ns
        self._idx = (self._idx + 1) % self._cap
        self._count = min(self._count + 1, self._cap)

    def sum_last_n(self, n: int) -> float:
        n = min(n, self._count)
        s = 0.0
        idx = (self._idx - 1) % self._cap
        for _ in range(n):
            s += self._buf[idx]
            idx = (idx - 1) % self._cap
        return s

    def values_last_n(self, n: int) -> list:
        n = min(n, self._count)
        result = []
        idx = (self._idx - 1) % self._cap
        for _ in range(n):
            result.append(self._buf[idx])
            idx = (idx - 1) % self._cap
        result.reverse()
        return result

    def ts_last_n(self, n: int) -> list:
        n = min(n, self._count)
        result = []
        idx = (self._idx - 1) % self._cap
        for _ in range(n):
            result.append(self._ts[idx])
            idx = (idx - 1) % self._cap
        result.reverse()
        return result

    def count(self) -> int:
        return self._count

    def reset(self):
        self._idx = 0
        self._count = 0


# ─────────────────────────────────────────────
# Trade accumulator
# ─────────────────────────────────────────────

@dataclass
class TradeAccumulator:
    """Accumulates buy/sell volume and counts via exponential decay."""
    buy_vol: MultiScaleEMA = field(default_factory=MultiScaleEMA)
    sell_vol: MultiScaleEMA = field(default_factory=MultiScaleEMA)
    buy_count: MultiScaleEMA = field(default_factory=MultiScaleEMA)
    sell_count: MultiScaleEMA = field(default_factory=MultiScaleEMA)
    dollar_vol: MultiScaleEMA = field(default_factory=MultiScaleEMA)
    last_trade_ns: int = 0
    # Event-clock ring buffers
    trade_signs: RingBuffer = field(default_factory=lambda: RingBuffer(128))
    trade_sizes: RingBuffer = field(default_factory=lambda: RingBuffer(128))
    inter_arrival: RingBuffer = field(default_factory=lambda: RingBuffer(128))

    def on_trade(self, price: float, size: int, sign: int, ts_ns: int):
        if sign > 0:
            self.buy_vol.add_impulse(float(size), ts_ns)
            self.buy_count.add_impulse(1.0, ts_ns)
        elif sign < 0:
            self.sell_vol.add_impulse(float(size), ts_ns)
            self.sell_count.add_impulse(1.0, ts_ns)
        self.dollar_vol.add_impulse(price * size, ts_ns)

        self.trade_signs.push(float(sign), ts_ns)
        self.trade_sizes.push(float(size), ts_ns)
        if self.last_trade_ns > 0:
            gap = (ts_ns - self.last_trade_ns) / 1e6  # ms
            self.inter_arrival.push(gap, ts_ns)
        self.last_trade_ns = ts_ns

    def reset(self):
        self.buy_vol.reset(); self.sell_vol.reset()
        self.buy_count.reset(); self.sell_count.reset()
        self.dollar_vol.reset()
        self.last_trade_ns = 0
        self.trade_signs.reset(); self.trade_sizes.reset()
        self.inter_arrival.reset()


# ─────────────────────────────────────────────
# Decision-event detector
# ─────────────────────────────────────────────

class DecisionDetector:
    """Determines when to evaluate factors and possibly trade."""

    def __init__(self, min_cooldown_ns: int = 200_000_000):  # 200ms default
        self.min_cooldown_ns = min_cooldown_ns
        self.last_decision_ns: int = 0

    def should_decide(self, qs: QuoteState, qt: QuoteTransition,
                      trade_acc: TradeAccumulator, ts_ns: int,
                      motif_score: float = 0.0,
                      intensity_threshold: float = 5.0) -> bool:
        """
        Fire a decision event when any of:
         - spread changed
         - best bid/ask price changed
         - trade intensity burst
         - motif score burst
         - min cooldown exceeded
        """
        if ts_ns - self.last_decision_ns < self.min_cooldown_ns:
            return False

        # Spread or price change
        if qt.bid_up or qt.bid_down or qt.ask_up or qt.ask_down:
            return True

        # Intensity burst (check fast-scale)
        bv_f, _, _ = trade_acc.buy_vol.values(ts_ns)
        sv_f, _, _ = trade_acc.sell_vol.values(ts_ns)
        if bv_f > intensity_threshold or sv_f > intensity_threshold:
            return True

        # Motif burst
        if abs(motif_score) > 2.0:
            return True

        # Cooldown fallback (500ms since last decision)
        if ts_ns - self.last_decision_ns > 500_000_000:
            return True

        return False

    def mark_decided(self, ts_ns: int):
        self.last_decision_ns = ts_ns

    def reset(self):
        self.last_decision_ns = 0


# ─────────────────────────────────────────────
# Absorption tracker
# ─────────────────────────────────────────────

class AbsorptionTracker:
    """
    Tracks ask/bid depletion and refresh while the price level holds.
    """

    def __init__(self):
        self.ask_level: float = 0.0
        self.bid_level: float = 0.0
        self.ask_initial_sz: int = 0
        self.bid_initial_sz: int = 0
        self.cum_buy_vol_same_ask: float = 0.0
        self.cum_sell_vol_same_bid: float = 0.0
        self.ask_refresh_sz_same: float = 0.0
        self.bid_refresh_sz_same: float = 0.0

    def on_quote(self, qs: QuoteState, tick_size: float):
        eps = tick_size * 0.5
        # Ask level tracking
        if abs(qs.ask_px - self.ask_level) > eps:
            # Ask level changed — reset
            self.ask_level = qs.ask_px
            self.ask_initial_sz = qs.ask_sz
            self.cum_buy_vol_same_ask = 0.0
            self.ask_refresh_sz_same = 0.0
        else:
            # Same ask level — track refresh
            if qs.ask_sz > qs.prev_ask_sz:
                self.ask_refresh_sz_same += (qs.ask_sz - qs.prev_ask_sz)

        # Bid level tracking
        if abs(qs.bid_px - self.bid_level) > eps:
            self.bid_level = qs.bid_px
            self.bid_initial_sz = qs.bid_sz
            self.cum_sell_vol_same_bid = 0.0
            self.bid_refresh_sz_same = 0.0
        else:
            if qs.bid_sz > qs.prev_bid_sz:
                self.bid_refresh_sz_same += (qs.bid_sz - qs.prev_bid_sz)

    def on_trade(self, sign: int, size: int):
        if sign > 0:
            self.cum_buy_vol_same_ask += size
        elif sign < 0:
            self.cum_sell_vol_same_bid += size

    def ask_depletion(self) -> float:
        if self.ask_initial_sz > 0:
            return self.cum_buy_vol_same_ask / self.ask_initial_sz
        return 0.0

    def bid_depletion(self) -> float:
        if self.bid_initial_sz > 0:
            return self.cum_sell_vol_same_bid / self.bid_initial_sz
        return 0.0

    def ask_exhaustion_ratio(self) -> float:
        return self.cum_buy_vol_same_ask / (1.0 + self.ask_refresh_sz_same)

    def bid_exhaustion_ratio(self) -> float:
        return self.cum_sell_vol_same_bid / (1.0 + self.bid_refresh_sz_same)

    def reset(self):
        self.ask_level = 0.0
        self.bid_level = 0.0
        self.ask_initial_sz = 0
        self.bid_initial_sz = 0
        self.cum_buy_vol_same_ask = 0.0
        self.cum_sell_vol_same_bid = 0.0
        self.ask_refresh_sz_same = 0.0
        self.bid_refresh_sz_same = 0.0


# ─────────────────────────────────────────────
# Motif tracker
# ─────────────────────────────────────────────

# Motif tokens
MOTIF_TB_PLUS = "TB+"   # aggressive buy trade
MOTIF_TS_MINUS = "TS-"  # aggressive sell trade
MOTIF_AQ_MINUS = "AQ-"  # ask same price size down
MOTIF_AQ_PLUS = "AQ+"   # ask same price size up (refresh)
MOTIF_AU = "AU"          # ask price up
MOTIF_AD = "AD"          # ask price down
MOTIF_BQ_MINUS = "BQ-"  # bid same price size down
MOTIF_BQ_PLUS = "BQ+"   # bid same price size up (refresh)
MOTIF_BU = "BU"          # bid price up
MOTIF_BD = "BD"          # bid price down


class MotifTracker:
    """
    Tracks motif sequences for pattern-based factors.
    Maintains a fixed-length recent-motif buffer and computes motif scores.
    """

    def __init__(self, capacity: int = 64):
        self._tokens: list[str] = []
        self._ts: list[int] = []
        self._cap = capacity

    def push(self, token: str, ts_ns: int):
        self._tokens.append(token)
        self._ts.append(ts_ns)
        if len(self._tokens) > self._cap:
            self._tokens.pop(0)
            self._ts.pop(0)

    def push_from_quote(self, qt: QuoteTransition, ts_ns: int):
        if qt.ask_up:
            self.push(MOTIF_AU, ts_ns)
        if qt.ask_down:
            self.push(MOTIF_AD, ts_ns)
        if qt.bid_up:
            self.push(MOTIF_BU, ts_ns)
        if qt.bid_down:
            self.push(MOTIF_BD, ts_ns)
        if qt.ask_deplete:
            self.push(MOTIF_AQ_MINUS, ts_ns)
        if qt.ask_refresh:
            self.push(MOTIF_AQ_PLUS, ts_ns)
        if qt.bid_deplete:
            self.push(MOTIF_BQ_MINUS, ts_ns)
        if qt.bid_refresh:
            self.push(MOTIF_BQ_PLUS, ts_ns)

    def push_from_trade(self, sign: int, ts_ns: int):
        if sign > 0:
            self.push(MOTIF_TB_PLUS, ts_ns)
        elif sign < 0:
            self.push(MOTIF_TS_MINUS, ts_ns)

    def _count_bigram_in_window(self, a: str, b: str, window_ns: int,
                                 ts_now: int) -> int:
        """Count how often token a is followed by token b within window."""
        count = 0
        cutoff = ts_now - window_ns
        for i in range(len(self._tokens) - 1):
            if self._ts[i] < cutoff:
                continue
            if self._tokens[i] == a and self._tokens[i + 1] == b:
                count += 1
        return count

    def _count_token_in_window(self, tok: str, window_ns: int, ts_now: int) -> int:
        count = 0
        cutoff = ts_now - window_ns
        for i in range(len(self._tokens)):
            if self._ts[i] >= cutoff and self._tokens[i] == tok:
                count += 1
        return count

    def buy_followthrough_score(self, ts_now: int, window_ns: int = 3_000_000_000) -> float:
        """Higher = buy trades are followed by ask depletion or ask_up."""
        s = 0.0
        s += self._count_bigram_in_window(MOTIF_TB_PLUS, MOTIF_AQ_MINUS, window_ns, ts_now)
        s += 2.0 * self._count_bigram_in_window(MOTIF_TB_PLUS, MOTIF_AU, window_ns, ts_now)
        return s

    def buy_failure_score(self, ts_now: int, window_ns: int = 3_000_000_000) -> float:
        """Higher = buy trades are absorbed (ask refreshes)."""
        s = 0.0
        s += self._count_bigram_in_window(MOTIF_TB_PLUS, MOTIF_AQ_PLUS, window_ns, ts_now)
        return s

    def sell_followthrough_score(self, ts_now: int, window_ns: int = 3_000_000_000) -> float:
        s = 0.0
        s += self._count_bigram_in_window(MOTIF_TS_MINUS, MOTIF_BQ_MINUS, window_ns, ts_now)
        s += 2.0 * self._count_bigram_in_window(MOTIF_TS_MINUS, MOTIF_BD, window_ns, ts_now)
        return s

    def sell_failure_score(self, ts_now: int, window_ns: int = 3_000_000_000) -> float:
        s = 0.0
        s += self._count_bigram_in_window(MOTIF_TS_MINUS, MOTIF_BQ_PLUS, window_ns, ts_now)
        return s

    def motif_net_buy(self, ts_now: int, window_ns: int = 3_000_000_000) -> float:
        return self.buy_followthrough_score(ts_now, window_ns) - self.buy_failure_score(ts_now, window_ns)

    def motif_net_sell(self, ts_now: int, window_ns: int = 3_000_000_000) -> float:
        return self.sell_followthrough_score(ts_now, window_ns) - self.sell_failure_score(ts_now, window_ns)

    def reset(self):
        self._tokens.clear()
        self._ts.clear()
