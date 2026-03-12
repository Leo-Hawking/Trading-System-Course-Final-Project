"""
Unit tests for label consistency.

Verifies:
  1. Y_long == (MFE_long >= tp_ticks) for all valid samples
  2. Y_short == (MFE_short >= tp_ticks) for all valid samples
  3. Y_tbs_long.sum() <= Y_long.sum()
  4. Y_tbs_short.sum() <= Y_short.sum()
  5. Constant-path edge case: Y_long=0, Y_short=0, MFE_long<0, MFE_short<0
  6. Monotone-up path: Y_long=1, MFE_long>=tp
  7. Monotone-down path: Y_short=1, MFE_short>=tp
  8. SL doesn't trigger at entry when spread == 1 tick
"""
import numpy as np
import pytest

# Direct import of the Numba kernel (avoids needing full package install)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from strategy.mhf_system.labels import (
    _compute_labels_at_indices, _find_exec_indices, _ffill_inplace,
)


TICK = 0.01
TP_TICKS = 1.0
SL_TICKS = 2.0   # PnL-based: must > spread (1 tick) to avoid immediate trigger
TP_VAL = TP_TICKS * TICK
SL_VAL = SL_TICKS * TICK
LATENCY_NS = np.int64(200_000_000)  # 200ms
HORIZON_NS = np.int64(2_000_000_000)  # 2s


def _make_ts(n, start=0, step_ns=10_000_000):
    """Generate n timestamps spaced step_ns apart."""
    return np.arange(start, start + n * step_ns, step_ns, dtype=np.int64)


def _compute_with_exec(decision_idx, ts, bp, ap, horizon_ns, tp_val, sl_val, tick, latency_ns, is_quote=None):
    """Helper: find exec indices then compute labels."""
    if is_quote is None:
        is_quote = np.ones(len(ts), dtype=np.int8)
    exec_idx = _find_exec_indices(decision_idx, ts, is_quote, latency_ns)
    return _compute_labels_at_indices(
        exec_idx, ts, bp, ap, horizon_ns, tp_val, sl_val, tick,
    )


class TestConstantPath:
    """Quotes never change after decision."""

    def test_no_barriers_hit(self):
        N = 100
        ts = _make_ts(N)
        bp = np.full(N, 10.00)
        ap = np.full(N, 10.01)
        decision_idx = np.array([0], dtype=np.int64)

        (yl, ys, tbl, tbs, ft,
         mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
            decision_idx, ts, bp, ap, HORIZON_NS,
            TP_VAL, SL_VAL, TICK, LATENCY_NS,
        )

        assert yl[0] == 0.0, "Y_long should be 0 on constant path"
        assert ys[0] == 0.0, "Y_short should be 0 on constant path"
        assert tbl[0] == 0.0, "Y_tbs_long should be 0"
        assert tbs[0] == 0.0, "Y_tbs_short should be 0"
        assert ft[0] == 0.0, "first_touch should be NEITHER"
        assert mfe_l[0] < 0, "MFE_long should be negative (paying spread)"
        assert mfe_s[0] < 0, "MFE_short should be negative (paying spread)"

    def test_sl_not_immediate(self):
        """SL must NOT trigger at entry when spread == 1 tick."""
        N = 100
        ts = _make_ts(N)
        bp = np.full(N, 10.00)
        ap = np.full(N, 10.01)  # spread = 1 tick
        decision_idx = np.array([0], dtype=np.int64)

        (yl, ys, tbl, tbs, ft,
         mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
            decision_idx, ts, bp, ap, HORIZON_NS,
            TP_VAL, SL_VAL, TICK, LATENCY_NS,
        )

        # With PnL-based SL: SL for long = ask_e - sl = 10.01 - 0.02 = 9.99
        # Future bid is always 10.00 > 9.99, so SL should NOT trigger
        assert tbl[0] == 0.0, "tbs_long should be 0 (neither hit, not SL)"

        # SL for short = bid_e + sl = 10.00 + 0.02 = 10.02
        # Future ask is always 10.01 < 10.02, so SL should NOT trigger
        assert tbs[0] == 0.0, "tbs_short should be 0 (neither hit, not SL)"


class TestMonotoneUp:
    """Bid rises monotonically until TP is hit."""

    def test_long_tp_hit(self):
        N = 100
        ts = _make_ts(N)
        bp = np.full(N, 10.00)
        ap = np.full(N, 10.01)

        # After latency offset, gradually raise bid to ask_e + tp = 10.02
        latency_idx = 21  # ~210ms > 200ms latency
        for i in range(latency_idx + 10, N):
            bp[i] = 10.02  # bid reaches ask_e + tp_val

        decision_idx = np.array([0], dtype=np.int64)

        (yl, ys, tbl, tbs, ft,
         mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
            decision_idx, ts, bp, ap, HORIZON_NS,
            TP_VAL, SL_VAL, TICK, LATENCY_NS,
        )

        assert yl[0] == 1.0, "Y_long should be 1 when bid rises to TP"
        assert mfe_l[0] >= TP_TICKS, "MFE_long should be >= tp_ticks"
        assert tbl[0] == 1.0, "Y_tbs_long should be 1 (TP before SL)"
        assert ft[0] == 1.0, "first_touch should be UP_FIRST"


class TestMonotoneDown:
    """Ask falls monotonically until short TP is hit."""

    def test_short_tp_hit(self):
        N = 100
        ts = _make_ts(N)
        bp = np.full(N, 10.00)
        ap = np.full(N, 10.01)

        # After latency, drop ask to bid_e - tp = 9.99
        latency_idx = 21
        for i in range(latency_idx + 10, N):
            ap[i] = 9.99  # ask drops to bid_e - tp_val

        decision_idx = np.array([0], dtype=np.int64)

        (yl, ys, tbl, tbs, ft,
         mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
            decision_idx, ts, bp, ap, HORIZON_NS,
            TP_VAL, SL_VAL, TICK, LATENCY_NS,
        )

        assert ys[0] == 1.0, "Y_short should be 1 when ask falls to TP"
        assert mfe_s[0] >= TP_TICKS, "MFE_short should be >= tp_ticks"
        assert tbs[0] == 1.0, "Y_tbs_short should be 1 (TP before SL)"
        assert ft[0] == -1.0, "first_touch should be DOWN_FIRST"


class TestExecPointQuoteOnly:
    """Exec index must land on a quote event, not a trade."""

    def test_skips_trade_events(self):
        N = 50
        ts = _make_ts(N)
        bp = np.full(N, 10.00)
        ap = np.full(N, 10.01)

        # Mark some events as trades (0=trade, 1=quote)
        is_quote = np.ones(N, dtype=np.int8)
        # Make events 20-25 trades (right at latency boundary ~200ms)
        is_quote[20:26] = 0
        # First quote at or after latency should be index 26

        decision_idx = np.array([0], dtype=np.int64)
        exec_idx = _find_exec_indices(decision_idx, ts, is_quote, LATENCY_NS)

        # Latency = 200ms, step = 10ms, so target time = ts[0] + 200ms = ts[20]
        # Events 20-25 are trades, so exec_idx should be 26
        assert exec_idx[0] == 26, f"Exec should skip trades, got {exec_idx[0]}"


class TestConsistencyInvariants:
    """Verify algebraic invariants across many samples."""

    def _make_random_scenario(self, rng, n_events=200, n_decisions=5):
        ts = _make_ts(n_events)
        base_bid = 10.00
        # Random walk
        walk = rng.normal(0, 0.005, n_events).cumsum()
        bp = np.round(base_bid + walk, 2)
        ap = bp + 0.01  # 1-tick spread

        # Ensure positive prices
        bp = np.maximum(bp, 1.0)
        ap = np.maximum(ap, bp + 0.01)

        # Place decisions in first quarter
        decision_idx = np.sort(
            rng.choice(n_events // 4, size=n_decisions, replace=False)
        ).astype(np.int64)

        return ts, bp, ap, decision_idx

    def test_mfe_y_long_consistency(self):
        """Y_long == 1 iff MFE_long >= tp_ticks for all valid samples."""
        rng = np.random.RandomState(42)
        for _ in range(20):
            ts, bp, ap, didx = self._make_random_scenario(rng)
            (yl, ys, tbl, tbs, ft,
             mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
                didx, ts, bp, ap, HORIZON_NS,
                TP_VAL, SL_VAL, TICK, LATENCY_NS,
            )
            mask = (~np.isnan(yl)) & (~np.isnan(mfe_l))
            if mask.sum() == 0:
                continue
            np.testing.assert_array_equal(
                (yl[mask] == 1), (mfe_l[mask] >= TP_TICKS),
                err_msg="Y_long must equal (MFE_long >= tp_ticks)"
            )

    def test_mfe_y_short_consistency(self):
        """Y_short == 1 iff MFE_short >= tp_ticks for all valid samples."""
        rng = np.random.RandomState(123)
        for _ in range(20):
            ts, bp, ap, didx = self._make_random_scenario(rng)
            (yl, ys, tbl, tbs, ft,
             mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
                didx, ts, bp, ap, HORIZON_NS,
                TP_VAL, SL_VAL, TICK, LATENCY_NS,
            )
            mask = (~np.isnan(ys)) & (~np.isnan(mfe_s))
            if mask.sum() == 0:
                continue
            np.testing.assert_array_equal(
                (ys[mask] == 1), (mfe_s[mask] >= TP_TICKS),
                err_msg="Y_short must equal (MFE_short >= tp_ticks)"
            )

    def test_tbs_bounded_by_y(self):
        """Y_tbs_long.sum() <= Y_long.sum() and Y_tbs_short.sum() <= Y_short.sum()."""
        rng = np.random.RandomState(7)
        for _ in range(20):
            ts, bp, ap, didx = self._make_random_scenario(rng)
            (yl, ys, tbl, tbs, ft,
             mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
                didx, ts, bp, ap, HORIZON_NS,
                TP_VAL, SL_VAL, TICK, LATENCY_NS,
            )
            mask_l = (~np.isnan(tbl)) & (~np.isnan(yl))
            mask_s = (~np.isnan(tbs)) & (~np.isnan(ys))
            if mask_l.sum() > 0:
                assert tbl[mask_l].sum() <= yl[mask_l].sum(), \
                    "Y_tbs_long.sum() must be <= Y_long.sum()"
            if mask_s.sum() > 0:
                assert tbs[mask_s].sum() <= ys[mask_s].sum(), \
                    "Y_tbs_short.sum() must be <= Y_short.sum()"

    def test_first_touch_exclusive(self):
        """first_touch should never have both UP and DOWN for same sample."""
        rng = np.random.RandomState(99)
        for _ in range(20):
            ts, bp, ap, didx = self._make_random_scenario(rng)
            (yl, ys, tbl, tbs, ft,
             mfe_l, mae_l, mfe_s, mae_s) = _compute_with_exec(
                didx, ts, bp, ap, HORIZON_NS,
                TP_VAL, SL_VAL, TICK, LATENCY_NS,
            )
            mask = ~np.isnan(ft)
            vals = ft[mask]
            # All values should be -1, 0, or 1
            assert np.all(np.isin(vals, [-1.0, 0.0, 1.0])), \
                f"first_touch has invalid values: {np.unique(vals)}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
