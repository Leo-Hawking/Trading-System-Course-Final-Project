"""
Executable label construction — Numba-accelerated.

Labels are based on future bid/ask paths, NOT mid returns.
Targets Alpaca paper's quote-based fill simulation.

Key design decisions:
  - Execution latency: t_exec = first QUOTE timestamp >= t_sig + latency.
    Only quote events carry real BBO updates; trade events are excluded from
    exec-point search to avoid stale forward-filled prices.
  - SL reference: stop-loss is relative to liquidation price (bid for long, ask
    for short), NOT relative to entry cost.
  - Y_long / Y_short are derived from MFE (same computation path) to eliminate
    floating-point mismatch.
  - First-touch label: directional three-class label (UP_FIRST / DOWN_FIRST /
    NEITHER) for learning direction, not just barrier-touch probability.
"""
import os
import numpy as np
from numba import njit
from .config import TICK_SIZE, LABEL_CFG, EXEC_CFG


NUMBA_CACHE_ENABLED = os.getenv("MHF_NUMBA_CACHE", "").lower() in {"1", "true", "yes"}


def _mhf_njit(*args, **kwargs):
    """Default to in-memory JIT; opt into file cache explicitly via env var."""
    kwargs.setdefault("cache", NUMBA_CACHE_ENABLED)
    return njit(*args, **kwargs)


# ─────────────────────────────────────────────
# Numba kernels
# ─────────────────────────────────────────────

@_mhf_njit()
def _ffill_inplace(arr):
    """Forward-fill NaN in-place."""
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            arr[i] = arr[i - 1]


@_mhf_njit()
def _find_exec_indices(decision_idx, ts, is_quote, latency_ns):
    """
    For each decision, find the first QUOTE event at or after t_sig + latency.
    Returns int64[D] array; -1 means no valid exec point found.
    """
    D = len(decision_idx)
    N = len(ts)
    exec_idx = np.full(D, -1, dtype=np.int64)
    for di in range(D):
        qi = decision_idx[di]
        t_target = ts[qi] + latency_ns
        j = qi + 1
        while j < N:
            if ts[j] >= t_target and is_quote[j] == 1:
                exec_idx[di] = j
                break
            j += 1
    return exec_idx


@_mhf_njit()
def _compute_labels_at_indices(
    exec_idx_arr,   # int64[D]  — execution-point indices (quote events only)
    ts,             # int64[N]
    bp,             # float64[N]  (forward-filled)
    ap,             # float64[N]  (forward-filled)
    horizon_ns,     # int64
    tp_val,         # float64  (tp in price, e.g. 0.01)
    sl_val,         # float64  (sl in price)
    tick_size,      # float64
):
    """
    For each execution index, scan forward within horizon and compute labels.

    Y_long / Y_short are derived from MFE to guarantee:
        Y_long == (MFE_long >= tp_ticks)

    SL is relative to liquidation price (bid_e for long, ask_e for short).

    Returns 9 arrays of length D.
    """
    D = len(exec_idx_arr)
    N = len(ts)
    tp_ticks = tp_val / tick_size

    Y_long = np.full(D, np.nan)
    Y_short = np.full(D, np.nan)
    Y_tbs_long = np.full(D, np.nan)
    Y_tbs_short = np.full(D, np.nan)
    Y_first_touch = np.full(D, np.nan)
    MFE_long = np.full(D, np.nan)
    MAE_long = np.full(D, np.nan)
    MFE_short = np.full(D, np.nan)
    MAE_short = np.full(D, np.nan)

    for di in range(D):
        ei = exec_idx_arr[di]
        if ei < 0 or ei >= N:
            continue

        ask_e = ap[ei]
        bid_e = bp[ei]
        if np.isnan(ask_e) or np.isnan(bid_e) or ask_e <= 0 or bid_e <= 0:
            continue

        end_t = ts[ei] + horizon_ns

        # Long: buy at ask_e, SL relative to entry cost (PnL-based)
        long_stop = ask_e - sl_val

        # Short: sell at bid_e, SL relative to entry cost (PnL-based)
        short_stop = bid_e + sl_val

        max_long_fav = -1e18
        max_long_adv = 1e18
        max_short_fav = -1e18
        max_short_adv = 1e18
        tbs_long = 0
        tbs_short = 0
        first_touch = 0
        long_done = False
        short_done = False
        ft_done = False

        j = ei + 1
        while j < N and ts[j] <= end_t:
            fb = bp[j]
            fa = ap[j]

            if not np.isnan(fb):
                exc = fb - ask_e
                if exc > max_long_fav:
                    max_long_fav = exc
                if exc < max_long_adv:
                    max_long_adv = exc
                if not long_done:
                    # Use same subtraction path as MFE to avoid FP mismatch
                    if exc / tick_size >= tp_ticks:
                        tbs_long = 1
                        long_done = True
                    elif fb <= long_stop:
                        tbs_long = 0
                        long_done = True

            if not np.isnan(fa):
                exc_s = bid_e - fa
                if exc_s > max_short_fav:
                    max_short_fav = exc_s
                if exc_s < max_short_adv:
                    max_short_adv = exc_s
                if not short_done:
                    # Use same subtraction path as MFE to avoid FP mismatch
                    if exc_s / tick_size >= tp_ticks:
                        tbs_short = 1
                        short_done = True
                    elif fa >= short_stop:
                        tbs_short = 0
                        short_done = True

            # First-touch: which TP barrier is hit first (ignores SL)
            if not ft_done:
                long_hit = (not np.isnan(fb)) and (fb - ask_e) / tick_size >= tp_ticks
                short_hit = (not np.isnan(fa)) and (bid_e - fa) / tick_size >= tp_ticks
                if long_hit and not short_hit:
                    first_touch = 1
                    ft_done = True
                elif short_hit and not long_hit:
                    first_touch = -1
                    ft_done = True
                elif long_hit and short_hit:
                    first_touch = 0
                    ft_done = True

            j += 1

        # MFE/MAE
        if max_long_fav > -1e17:
            mfe_l = max_long_fav / tick_size
            MFE_long[di] = mfe_l
            # Derive Y_long from MFE to guarantee consistency
            Y_long[di] = 1.0 if mfe_l >= tp_ticks else 0.0
        else:
            Y_long[di] = 0.0
        if max_long_adv < 1e17:
            MAE_long[di] = max_long_adv / tick_size

        if max_short_fav > -1e17:
            mfe_s = max_short_fav / tick_size
            MFE_short[di] = mfe_s
            Y_short[di] = 1.0 if mfe_s >= tp_ticks else 0.0
        else:
            Y_short[di] = 0.0
        if max_short_adv < 1e17:
            MAE_short[di] = max_short_adv / tick_size

        Y_tbs_long[di] = float(tbs_long)
        Y_tbs_short[di] = float(tbs_short)
        # FP safety: tbs can never exceed Y (if MFE didn't reach TP, TP wasn't hit)
        if Y_long[di] == 0.0:
            Y_tbs_long[di] = 0.0
        if Y_short[di] == 0.0:
            Y_tbs_short[di] = 0.0
        Y_first_touch[di] = float(first_touch)

    return (Y_long, Y_short, Y_tbs_long, Y_tbs_short, Y_first_touch,
            MFE_long, MAE_long, MFE_short, MAE_short)


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def label_columns() -> list[str]:
    cols = []
    for h_s in LABEL_CFG.horizons_s:
        suffix = f"_{h_s:g}s"
        cols.extend([
            f"Y_long{suffix}", f"Y_short{suffix}",
            f"Y_tbs_long{suffix}", f"Y_tbs_short{suffix}",
            f"Y_first_touch{suffix}",
            f"MFE_long{suffix}", f"MAE_long{suffix}",
            f"MFE_short{suffix}", f"MAE_short{suffix}",
        ])
    return cols


def compute_labels_at_decisions(
    ts: np.ndarray,           # int64[N]  event timestamps in ns
    bp: np.ndarray,           # float64[N]
    ap: np.ndarray,           # float64[N]
    decision_idx: np.ndarray, # int64[D]  indices of decision events
    tick_size: float = TICK_SIZE,
    is_quote: np.ndarray = None,  # int8[N]  1=quote event, 0=trade
) -> dict[str, np.ndarray]:
    """
    Compute executable labels only at the given decision indices.
    t_exec is the first QUOTE event at or after t_sig + latency.
    Returns dict mapping label name -> float64[D].
    """
    bp_ff = bp.copy(); _ffill_inplace(bp_ff)
    ap_ff = ap.copy(); _ffill_inplace(ap_ff)

    tp_val = LABEL_CFG.tp_ticks * tick_size
    sl_val = LABEL_CFG.sl_ticks * tick_size
    latency_ns = np.int64(EXEC_CFG.software_latency_ms * 1e6)
    decision_idx_64 = decision_idx.astype(np.int64)

    # Default: treat all events as quotes (backward compat)
    if is_quote is None:
        is_quote = np.ones(len(ts), dtype=np.int8)
    is_quote_i8 = is_quote.astype(np.int8)

    # Pre-compute execution indices: first QUOTE event >= t_sig + latency
    exec_indices = _find_exec_indices(
        decision_idx_64, ts, is_quote_i8, latency_ns
    )

    results: dict[str, np.ndarray] = {}
    for h_s in LABEL_CFG.horizons_s:
        h_ns = np.int64(h_s * 1e9)
        suffix = f"_{h_s:g}s"

        (yl, ys, tbl, tbs, ft,
         mfe_l, mae_l, mfe_s, mae_s) = _compute_labels_at_indices(
            exec_indices, ts, bp_ff, ap_ff, h_ns,
            tp_val, sl_val, tick_size,
        )
        results[f"Y_long{suffix}"] = yl
        results[f"Y_short{suffix}"] = ys
        results[f"Y_tbs_long{suffix}"] = tbl
        results[f"Y_tbs_short{suffix}"] = tbs
        results[f"Y_first_touch{suffix}"] = ft
        # Derived binary labels from first_touch (~10% positive each)
        ft_long = np.where(np.isnan(ft), np.nan, (ft == 1.0).astype(np.float64))
        ft_short = np.where(np.isnan(ft), np.nan, (ft == -1.0).astype(np.float64))
        results[f"Y_ft_long{suffix}"] = ft_long
        results[f"Y_ft_short{suffix}"] = ft_short
        results[f"MFE_long{suffix}"] = mfe_l
        results[f"MAE_long{suffix}"] = mae_l
        results[f"MFE_short{suffix}"] = mfe_s
        results[f"MAE_short{suffix}"] = mae_s

    return results
