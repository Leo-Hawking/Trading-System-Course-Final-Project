"""
Backtesting engine.
Replays historical event streams through the full pipeline:
  data → state machine → factors → labels (only at decisions) → model → execution → PnL
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from .config import (
    TICK_SIZE, FACTOR_CFG, EXEC_CFG, LABEL_CFG, RISK_CFG, DATA_DIR_QUOTES, DATA_DIR_TRADES,
)
from .data_loader import (
    load_parquet_dir, clean_quotes, clean_trades,
    sign_trades, build_event_stream,
)
from .state_machine import (
    QuoteState, QuoteTransition, TradeAccumulator,
    AbsorptionTracker, MotifTracker, DecisionDetector,
)
from .factors import FactorEngine, FACTOR_NAMES
from .labels import compute_labels_at_decisions
from .model import DualHeadModel, prepare_features, compute_edge
from .numba_engine import (
    compute_factor_matrix_for_day, simulate_linear_day,
    REASON_TP, REASON_SL, REASON_TIMEOUT, REASON_SIGNAL_REVERSAL,
    REASON_SPREAD_WIDENED, REASON_EOD,
)
from .risk import RiskManager


FACTOR_INDEX = {name: idx for idx, name in enumerate(FACTOR_NAMES)}
EXIT_REASON_MAP = {
    REASON_TP: "tp_hit",
    REASON_SL: "sl_hit",
    REASON_TIMEOUT: "timeout",
    REASON_SIGNAL_REVERSAL: "signal_reversal",
    REASON_SPREAD_WIDENED: "spread_widened",
    REASON_EOD: "eod_flatten",
}


@dataclass
class TradeRecord:
    date: str
    entry_time_ns: int
    exit_time_ns: int
    side: int
    entry_price: float
    exit_price: float
    size: int
    pnl_ticks: float
    exit_reason: str
    p_long: float = 0.0
    p_short: float = 0.0
    ev_long: float = 0.0
    ev_short: float = 0.0
    pnl_dollar: float = 0.0


class Backtester:
    """
    Event-driven backtester.
    Phase 1: Run state machine → collect decision-event factors + labels.
    Phase 2: Train model on decision events.
    Phase 3: Replay with model scoring and simulated execution.
    """

    def __init__(
        self,
        quotes_dir: str = str(DATA_DIR_QUOTES),
        trades_dir: str = str(DATA_DIR_TRADES),
        n_files: Optional[int] = None,
        tick_size: float = TICK_SIZE,
        model_type: str = "auto",
    ):
        self.quotes_dir = quotes_dir
        self.trades_dir = trades_dir
        self.n_files = n_files
        self.tick_size = tick_size
        self.model = DualHeadModel(model_type)
        self.trade_log: List[TradeRecord] = []
        # cached event arrays per day (set during generate)
        self._day_cache: dict = {}

    # ──────────────────────────────────────
    #  Helper: load + clean + merge
    # ──────────────────────────────────────

    def _load_events(self) -> pl.DataFrame:
        print("  Loading parquet files …")
        lf_q = load_parquet_dir(self.quotes_dir, self.n_files)
        lf_t = load_parquet_dir(self.trades_dir, self.n_files)
        q_clean = clean_quotes(lf_q)
        t_clean = clean_trades(lf_t)
        t_signed = sign_trades(t_clean, q_clean)
        print("  Building event stream …")
        return build_event_stream(q_clean, t_signed)

    # ──────────────────────────────────────
    #  Helper: extract numpy from day df
    # ──────────────────────────────────────

    @staticmethod
    def _arrays(df: pl.DataFrame):
        ts = df["t"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        et = df["event_type"].to_numpy()
        bp = df["bp"].to_numpy().astype(np.float64)
        ap = df["ap"].to_numpy().astype(np.float64)
        bs = df["bs"].to_numpy().astype(np.float64)
        as_ = df["as_"].to_numpy().astype(np.float64)
        p = df["p"].to_numpy().astype(np.float64)
        s = df["s"].to_numpy().astype(np.float64)
        sign = df["sign"].to_numpy().astype(np.float64)
        regime = df["regime"].to_numpy() if "regime" in df.columns else None
        return ts, et, bp, ap, bs, as_, p, s, sign, regime

    # ──────────────────────────────────────
    #  State-machine pass (shared)
    # ──────────────────────────────────────

    @staticmethod
    def _run_sm(ts, et, bp, ap, bs, as_, p, s, sign, tick_size):
        """Run the accelerated day kernel, return (factor_matrix, decision_indices, is_quote)."""
        event_is_quote = np.where(et == "Q", 1, 0).astype(np.int8)
        factor_matrix, decision_idx, is_quote = compute_factor_matrix_for_day(
            ts=ts,
            event_is_quote=event_is_quote,
            bp=bp,
            ap=ap,
            bs=bs,
            as_=as_,
            p=p,
            s=s,
            sign=sign,
            tick_size=tick_size,
            ema_fast_ms=FACTOR_CFG.ema_fast_ms,
            ema_mid_ms=FACTOR_CFG.ema_mid_ms,
            ema_slow_ms=FACTOR_CFG.ema_slow_ms,
        )
        return factor_matrix, decision_idx, is_quote

    @staticmethod
    def _decision_meta(date_str, decision_idx, regime_a, bp_a, ap_a, tick_size):
        n = len(decision_idx)
        empty = {
            "date": np.zeros(0, dtype="<U10"),
            "decision_local_idx": np.zeros(0, dtype=np.int64),
            "regime_code": np.zeros(0, dtype=np.int8),
            "spread_ticks": np.zeros(0, dtype=np.float64),
        }
        if n == 0:
            return empty

        regime_code = np.zeros(n, dtype=np.int8)
        if regime_a is not None:
            regime_vals = regime_a[decision_idx]
            regime_code = np.where(
                regime_vals == "early", 1,
                np.where(regime_vals == "late", 2, 0)
            ).astype(np.int8)

        spread_ticks = (ap_a[decision_idx] - bp_a[decision_idx]) / tick_size
        return {
            "date": np.full(n, str(date_str), dtype="<U10"),
            "decision_local_idx": np.arange(n, dtype=np.int64),
            "regime_code": regime_code,
            "spread_ticks": spread_ticks.astype(np.float64),
        }

    @staticmethod
    def _concat_decision_meta(meta_parts):
        if not meta_parts:
            return {
                "date": np.zeros(0, dtype="<U10"),
                "decision_local_idx": np.zeros(0, dtype=np.int64),
                "regime_code": np.zeros(0, dtype=np.int8),
                "spread_ticks": np.zeros(0, dtype=np.float64),
            }
        keys = meta_parts[0].keys()
        return {key: np.concatenate([part[key] for part in meta_parts]) for key in keys}

    @staticmethod
    def _slice_rows(X, mask):
        if hasattr(X, "iloc"):
            return X.loc[mask].reset_index(drop=True)
        return X[mask]

    @staticmethod
    def _subset_decision_meta(decision_meta, mask):
        if decision_meta is None:
            return None
        return {key: np.asarray(value)[mask] for key, value in decision_meta.items()}

    @staticmethod
    def tradable_decision_mask(factor_rows, decision_meta) -> np.ndarray:
        n = factor_rows.shape[0]
        mask = np.ones(n, dtype=bool)
        if n == 0:
            return mask

        tight = factor_rows[:, FACTOR_INDEX["tight_spread_frac"]]
        vol = factor_rows[:, FACTOR_INDEX["vol_over_spread"]]
        mask &= np.isfinite(tight) & (tight >= EXEC_CFG.tight_spread_frac_min)
        mask &= np.isfinite(vol) & (vol >= EXEC_CFG.vol_over_spread_min)

        if decision_meta is not None:
            spread_ticks = np.asarray(decision_meta.get("spread_ticks", np.zeros(n)), dtype=np.float64)
            regime_code = np.asarray(decision_meta.get("regime_code", np.zeros(n)), dtype=np.int8)
            mask &= np.isfinite(spread_ticks) & (spread_ticks <= RISK_CFG.max_spread_to_trade)
            mask &= (regime_code == 0)

        return mask

    @classmethod
    def filter_model_dataset(
        cls,
        X,
        labels,
        factor_rows,
        decision_meta,
        label_name,
        label_short_name,
        tradable_only: bool = True,
    ):
        n = factor_rows.shape[0]
        mask = np.ones(n, dtype=bool)
        if tradable_only:
            mask &= cls.tradable_decision_mask(factor_rows, decision_meta)
        if label_name in labels:
            mask &= ~np.isnan(labels[label_name])
        if label_short_name in labels:
            mask &= ~np.isnan(labels[label_short_name])

        X_f = cls._slice_rows(X, mask)
        factor_f = factor_rows[mask]
        labels_f = {key: value[mask] for key, value in labels.items()}
        meta_f = cls._subset_decision_meta(decision_meta, mask)
        return X_f, labels_f, factor_f, meta_f, mask

    @staticmethod
    def validation_start_by_date(decision_meta, split) -> dict[str, int]:
        if decision_meta is None:
            return {}
        dates = np.asarray(decision_meta.get("date", []))
        local_idx = np.asarray(decision_meta.get("decision_local_idx", []), dtype=np.int64)
        if split >= len(dates):
            return {}
        plan: dict[str, int] = {}
        for date_str, idx in zip(dates[split:], local_idx[split:]):
            key = str(date_str)
            if key not in plan:
                plan[key] = int(idx)
        return plan

    # ──────────────────────────────────────
    #  Phase 1: generate dataset
    # ──────────────────────────────────────

    def generate_dataset(self, verbose=True):
        events = self._load_events()
        if verbose:
            print(f"  Total events: {len(events):,}")

        dates = events["date"].unique().sort().to_list()
        factor_blocks: list[np.ndarray] = []
        all_labels: dict[str, list[np.ndarray]] = {}
        meta_parts: list[dict[str, np.ndarray]] = []

        for date in dates:
            if verbose:
                print(f"  {date} …", end=" ", flush=True)
            df = events.filter(pl.col("date") == date)
            ts, et, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a, reg = self._arrays(df)

            fr, didx, is_quote = self._run_sm(ts, et, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a, self.tick_size)
            if len(didx) == 0:
                if verbose:
                    print("0 decisions")
                continue

            # Numba-accelerated labels — pass is_quote for exec-point search
            lab = compute_labels_at_decisions(ts, bp_a, ap_a, didx, self.tick_size, is_quote)
            meta_parts.append(self._decision_meta(date, didx, reg, bp_a, ap_a, self.tick_size))

            if verbose:
                print(f"{len(didx):,} decisions")
            factor_blocks.append(fr)
            for k, v in lab.items():
                all_labels.setdefault(k, []).append(v)

        factor_matrix = (
            np.vstack(factor_blocks)
            if factor_blocks else
            np.zeros((0, len(FACTOR_NAMES)), dtype=np.float64)
        )
        X = prepare_features(factor_matrix)
        labels = {k: np.concatenate(v) for k, v in all_labels.items()}
        decision_meta = self._concat_decision_meta(meta_parts)

        if verbose:
            print(f"  Dataset: {X.shape[0]:,} rows × {X.shape[1]} factors")
            for k, v in labels.items():
                valid = (~np.isnan(v)).sum()
                if "MFE" in k or "MAE" in k:
                    valid_vals = v[~np.isnan(v)]
                    pos = (valid_vals > 0).sum() if len(valid_vals) > 0 else 0
                    mean_val = np.nanmean(v) if valid > 0 else 0.0
                    print(f"    {k}: {valid:,} valid, {pos:,} positive (>0), mean={mean_val:.2f}")
                elif "first_touch" in k:
                    valid_vals = v[~np.isnan(v)]
                    n_up = (valid_vals == 1).sum()
                    n_down = (valid_vals == -1).sum()
                    n_neither = (valid_vals == 0).sum()
                    print(f"    {k}: {valid:,} valid, UP={n_up:,} DOWN={n_down:,} NEITHER={n_neither:,}")
                else:
                    pos = (v == 1).sum()
                    print(f"    {k}: {valid:,} valid, {pos:,} positive ({pos/max(valid,1):.1%})")

        # ── Hard label consistency assertions ──
        tp_ticks = LABEL_CFG.tp_ticks
        for h_s in LABEL_CFG.horizons_s:
            suffix = f"_{h_s:g}s"

            yl = labels.get(f"Y_long{suffix}")
            mfe_l = labels.get(f"MFE_long{suffix}")
            tbs_l = labels.get(f"Y_tbs_long{suffix}")
            ys = labels.get(f"Y_short{suffix}")
            mfe_s = labels.get(f"MFE_short{suffix}")
            tbs_s = labels.get(f"Y_tbs_short{suffix}")

            # Assert Y_long == (MFE_long >= tp_ticks)
            if yl is not None and mfe_l is not None:
                mask = (~np.isnan(yl)) & (~np.isnan(mfe_l))
                if mask.sum() > 0:
                    expected = (mfe_l[mask] >= tp_ticks)
                    actual = (yl[mask] == 1)
                    if not np.array_equal(actual, expected):
                        n_mismatch = np.sum(actual != expected)
                        # Print audit table for up to 50 mismatched samples
                        mismatch_idx = np.where(mask)[0][actual != expected]
                        audit_n = min(50, len(mismatch_idx))
                        print(f"\n  ⚠ Y_long{suffix} vs MFE_long{suffix}: {n_mismatch} mismatches!")
                        print(f"  Audit (first {audit_n}):")
                        print(f"  {'idx':>8} {'Y_long':>8} {'MFE_long':>10} {'>=tp?':>6}")
                        for ai in range(audit_n):
                            idx = mismatch_idx[ai]
                            print(f"  {idx:8d} {yl[idx]:8.0f} {mfe_l[idx]:10.4f} "
                                  f"{'Y' if mfe_l[idx] >= tp_ticks else 'N':>6}")
                        raise AssertionError(
                            f"Y_long{suffix} != (MFE_long{suffix} >= {tp_ticks}): "
                            f"{n_mismatch} mismatches"
                        )

            # Assert Y_short == (MFE_short >= tp_ticks)
            if ys is not None and mfe_s is not None:
                mask = (~np.isnan(ys)) & (~np.isnan(mfe_s))
                if mask.sum() > 0:
                    expected = (mfe_s[mask] >= tp_ticks)
                    actual = (ys[mask] == 1)
                    if not np.array_equal(actual, expected):
                        n_mismatch = np.sum(actual != expected)
                        raise AssertionError(
                            f"Y_short{suffix} != (MFE_short{suffix} >= {tp_ticks}): "
                            f"{n_mismatch} mismatches"
                        )

            # Assert Y_tbs <= Y for both sides
            if tbs_l is not None and yl is not None:
                mask = (~np.isnan(tbs_l)) & (~np.isnan(yl))
                if mask.sum() > 0:
                    assert np.nansum(tbs_l[mask]) <= np.nansum(yl[mask]) + 0.5, \
                        f"Y_tbs_long{suffix}.sum() > Y_long{suffix}.sum()!"
            if tbs_s is not None and ys is not None:
                mask = (~np.isnan(tbs_s)) & (~np.isnan(ys))
                if mask.sum() > 0:
                    assert np.nansum(tbs_s[mask]) <= np.nansum(ys[mask]) + 0.5, \
                        f"Y_tbs_short{suffix}.sum() > Y_short{suffix}.sum()!"

        if verbose:
            print("  ✓ All label consistency assertions passed.")

        return X, labels, factor_matrix, decision_meta

    # ──────────────────────────────────────
    #  Phase 2: train
    # ──────────────────────────────────────

    def train_model(self, X, labels, train_frac=0.7,
                    label_name="Y_ft_long_2s",
                    label_short_name="Y_ft_short_2s",
                    factor_rows=None,
                    decision_meta=None,
                    tradable_only=True,
                    verbose=True):
        if factor_rows is None:
            raise ValueError("factor_rows is required for training so tradable filtering can match execution.")

        X_fit, labels_fit, _, meta_fit, _ = self.filter_model_dataset(
            X, labels, factor_rows, decision_meta,
            label_name=label_name,
            label_short_name=label_short_name,
            tradable_only=tradable_only,
        )
        n = X_fit.shape[0]
        split = int(n * train_frac)
        Xt = X_fit.iloc[:split] if hasattr(X_fit, "iloc") else X_fit[:split]
        Xv = X_fit.iloc[split:] if hasattr(X_fit, "iloc") else X_fit[split:]
        ylt = labels_fit[label_name][:split]
        ylv = labels_fit[label_name][split:]
        yst = labels_fit[label_short_name][:split]
        ysv = labels_fit[label_short_name][split:]
        if verbose:
            print(f"  Model rows: {n:,} / raw decisions {X.shape[0]:,}"
                  f"{' (tradable-only)' if tradable_only else ''}")
            print(f"  Train {split:,} / Val {n-split:,}")
        if split < 100 or n - split < 50:
            raise ValueError(
                f"Not enough tradable samples after filtering: train={split}, val={n - split}"
            )
        # Recency sample weights (exponential decay, newest=1.0)
        sw = None
        halflife_days = LABEL_CFG.recency_halflife_days
        if halflife_days > 0:
            n_days_est = max(1, len(set(
                meta_fit["date"][:split].tolist() if meta_fit and "date" in meta_fit else []
            )))
            samples_per_day = max(split / max(n_days_est, 1), 1.0)
            halflife_samples = halflife_days * samples_per_day
            age = np.arange(split, dtype=np.float64)[::-1]
            sw = np.exp(-age * np.log(2) / max(halflife_samples, 1.0))
        metrics = self.model.fit(Xt, ylt, yst, Xv, ylv, ysv, sample_weights=sw)
        if verbose:
            for k, v in metrics.items():
                print(f"    {k}: {v:.4f}")
        return metrics

    def print_validation_diagnostics(self, X, labels, factor_rows,
                                     decision_meta=None,
                                     train_frac=0.7,
                                     label_name="Y_ft_long_2s",
                                     label_short_name="Y_ft_short_2s",
                                     tradable_only=True):
        """Print validation-set diagnostics for tail quality, calibration, and gates."""
        if not self.model._fitted:
            print("  Validation diagnostics skipped: model is not fitted.")
            return

        X_fit, labels_fit, factor_fit, _, _ = self.filter_model_dataset(
            X, labels, factor_rows, decision_meta,
            label_name=label_name,
            label_short_name=label_short_name,
            tradable_only=tradable_only,
        )
        n = X_fit.shape[0]
        split = int(n * train_frac)
        if split >= n:
            print("  Validation diagnostics skipped: empty validation split.")
            return
        if label_name not in labels_fit or label_short_name not in labels_fit:
            print("  Validation diagnostics skipped: requested labels not found.")
            return

        Xv = X_fit.iloc[split:] if hasattr(X_fit, "iloc") else X_fit[split:]
        y_long = labels_fit[label_name][split:]
        y_short = labels_fit[label_short_name][split:]
        p_long, p_short = self.model.predict(Xv)

        print("\n─" * 60)
        print("VALIDATION DIAGNOSTICS")
        print("─" * 60)
        self._print_validation_top_tail(p_long, p_short, y_long, y_short)
        self._print_calibration_table("long", p_long, y_long)
        self._print_calibration_table("short", p_short, y_short)
        self._print_edge_bucket_table(p_long, p_short, y_long, y_short)

        tight_vals = self._factor_series(factor_fit[split:], "tight_spread_frac")
        vol_vals = self._factor_series(factor_fit[split:], "vol_over_spread")
        self._print_feature_stratification("tight_spread_frac", tight_vals, p_long, p_short, y_long, y_short)
        self._print_feature_stratification("vol_over_spread", vol_vals, p_long, p_short, y_long, y_short)

    # ──────────────────────────────────────
    #  Phase 3: simulate
    # ──────────────────────────────────────

    def simulate(self, verbose=True, decision_start_by_date: Optional[dict[str, int]] = None):
        events = self._load_events()
        dates = events["date"].unique().sort().to_list()
        self.trade_log = []
        linear_params = self.model.export_linear_params()

        # Precomputed prediction mode for non-linear models (LGB etc.)
        # Run state machine first to get decision-point factors, batch-predict,
        # then feed precomputed predictions into the numba simulation engine.
        precomp_by_date: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if linear_params is None and self.model._fitted:
            for date in dates:
                date_str = str(date)
                if decision_start_by_date is not None and date_str not in decision_start_by_date:
                    continue
                df = events.filter(pl.col("date") == date)
                arrays = self._arrays(df)
                ts_a, et_a, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a, _ = arrays
                factor_rows, _, _ = self._run_sm(
                    ts_a, et_a, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a,
                    self.tick_size,
                )
                if len(factor_rows) > 0:
                    X = prepare_features(factor_rows)
                    p_long, p_short = self.model.predict(X)
                    precomp_by_date[date_str] = (
                        np.ascontiguousarray(p_long, dtype=np.float64),
                        np.ascontiguousarray(p_short, dtype=np.float64),
                    )

        for date in dates:
            date_str = str(date)
            if decision_start_by_date is not None and date_str not in decision_start_by_date:
                continue
            if verbose:
                print(f"  Sim {date} …", end=" ", flush=True)
            df = events.filter(pl.col("date") == date)
            start_decision_idx = 0 if decision_start_by_date is None else int(decision_start_by_date[date_str])
            precomp = precomp_by_date.get(date_str)
            if linear_params is not None:
                n_trades = self._simulate_day_fast(df, date_str, linear_params, start_decision_idx)
            elif precomp is not None:
                n_trades = self._simulate_day_fast_precomputed(
                    df, date_str, precomp[0], precomp[1], start_decision_idx)
            else:
                n_trades = self._simulate_day_py(df, date_str, start_decision_idx)
            if verbose:
                print(f"{n_trades} trades")

        self.apply_equity_sizing()
        if verbose:
            self._print_summary()
        return self.trade_log

    # ──────────────────────────────────────
    #  Post-processing: equity-based position sizing
    # ──────────────────────────────────────

    def apply_equity_sizing(self,
                            initial_capital: float = EXEC_CFG.initial_capital,
                            equity_fraction: float = EXEC_CFG.equity_fraction):
        """Re-size all trades using rolling equity, compute pnl_dollar."""
        equity = initial_capital
        for t in self.trade_log:
            if t.entry_price <= 0:
                continue
            qty = int(equity * equity_fraction / t.entry_price)
            if qty <= 0:
                qty = 1
            t.size = qty
            t.pnl_dollar = t.pnl_ticks * self.tick_size * qty
            equity += t.pnl_dollar

    def _simulate_day_fast_precomputed(self, df: pl.DataFrame, date_str: str,
                                        precomp_p_long: np.ndarray, precomp_p_short: np.ndarray,
                                        decision_start_idx: int = 0) -> int:
        """Numba-accelerated simulation with pre-computed model predictions."""
        ts, et, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a, regime_a = self._arrays(df)
        event_is_quote = np.where(et == "Q", 1, 0).astype(np.int8)
        regime_codes = np.zeros(len(ts), dtype=np.int8)
        if regime_a is not None:
            regime_codes = np.where(
                regime_a == "early", 1,
                np.where(regime_a == "late", 2, 0)
            ).astype(np.int8)

        # Dummy linear params (not used when precomputed arrays are provided)
        n_factors = len(FACTOR_NAMES)
        dummy_coef = np.zeros(n_factors, dtype=np.float64)
        dummy_mean = np.zeros(n_factors, dtype=np.float64)
        dummy_scale = np.ones(n_factors, dtype=np.float64)

        sim = simulate_linear_day(
            ts=ts,
            event_is_quote=event_is_quote,
            regime_codes=regime_codes,
            bp=bp_a,
            ap=ap_a,
            bs=bs_a,
            as_=as_a,
            p=p_a,
            s=s_a,
            sign=sign_a,
            tick_size=self.tick_size,
            ema_fast_ms=FACTOR_CFG.ema_fast_ms,
            ema_mid_ms=FACTOR_CFG.ema_mid_ms,
            ema_slow_ms=FACTOR_CFG.ema_slow_ms,
            long_coef=dummy_coef,
            long_intercept=0.0,
            long_mean=dummy_mean,
            long_scale=dummy_scale,
            short_coef=dummy_coef,
            short_intercept=0.0,
            short_mean=dummy_mean,
            short_scale=dummy_scale,
            opportunity_threshold=EXEC_CFG.opportunity_threshold,
            edge_threshold=EXEC_CFG.edge_threshold,
            tight_spread_frac_min=EXEC_CFG.tight_spread_frac_min,
            vol_over_spread_min=EXEC_CFG.vol_over_spread_min,
            max_hold_ns=int(EXEC_CFG.max_hold_s * 1e9),
            cooldown_ns=int(EXEC_CFG.cooldown_s * 1e9),
            exec_tp_ticks=EXEC_CFG.tp_ticks,
            exec_sl_ticks=EXEC_CFG.sl_ticks,
            max_position=EXEC_CFG.max_position,
            max_spread_to_trade=RISK_CFG.max_spread_to_trade,
            max_trades_per_minute=RISK_CFG.max_trades_per_minute,
            max_consecutive_losses=RISK_CFG.max_consecutive_losses,
            max_daily_loss_ticks=RISK_CFG.max_daily_loss_ticks,
            decision_start_idx=decision_start_idx,
            precomp_p_long=precomp_p_long,
            precomp_p_short=precomp_p_short,
        )

        (entry_times, exit_times, sides, entry_prices, exit_prices, pnl_ticks,
         sizes, p_longs, p_shorts, opportunities, edges, reasons) = sim

        day_trades = []
        for i in range(len(entry_times)):
            day_trades.append(TradeRecord(
                date=date_str,
                entry_time_ns=int(entry_times[i]),
                exit_time_ns=int(exit_times[i]),
                side=int(sides[i]),
                entry_price=float(entry_prices[i]),
                exit_price=float(exit_prices[i]),
                size=int(sizes[i]),
                pnl_ticks=float(pnl_ticks[i]),
                exit_reason=EXIT_REASON_MAP.get(int(reasons[i]), "unknown"),
                p_long=float(p_longs[i]),
                p_short=float(p_shorts[i]),
                ev_long=float(opportunities[i]),
                ev_short=float(edges[i]),
            ))

        self.trade_log.extend(day_trades)
        return len(day_trades)

    def _simulate_day_fast(self, df: pl.DataFrame, date_str: str, linear_params: dict,
                           decision_start_idx: int = 0) -> int:
        ts, et, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a, regime_a = self._arrays(df)
        event_is_quote = np.where(et == "Q", 1, 0).astype(np.int8)
        regime_codes = np.zeros(len(ts), dtype=np.int8)
        if regime_a is not None:
            regime_codes = np.where(
                regime_a == "early", 1,
                np.where(regime_a == "late", 2, 0)
            ).astype(np.int8)

        sim = simulate_linear_day(
            ts=ts,
            event_is_quote=event_is_quote,
            regime_codes=regime_codes,
            bp=bp_a,
            ap=ap_a,
            bs=bs_a,
            as_=as_a,
            p=p_a,
            s=s_a,
            sign=sign_a,
            tick_size=self.tick_size,
            ema_fast_ms=FACTOR_CFG.ema_fast_ms,
            ema_mid_ms=FACTOR_CFG.ema_mid_ms,
            ema_slow_ms=FACTOR_CFG.ema_slow_ms,
            long_coef=linear_params["long"]["coef"],
            long_intercept=linear_params["long"]["intercept"],
            long_mean=linear_params["long"]["mean"],
            long_scale=linear_params["long"]["scale"],
            short_coef=linear_params["short"]["coef"],
            short_intercept=linear_params["short"]["intercept"],
            short_mean=linear_params["short"]["mean"],
            short_scale=linear_params["short"]["scale"],
            opportunity_threshold=EXEC_CFG.opportunity_threshold,
            edge_threshold=EXEC_CFG.edge_threshold,
            tight_spread_frac_min=EXEC_CFG.tight_spread_frac_min,
            vol_over_spread_min=EXEC_CFG.vol_over_spread_min,
            max_hold_ns=int(EXEC_CFG.max_hold_s * 1e9),
            cooldown_ns=int(EXEC_CFG.cooldown_s * 1e9),
            exec_tp_ticks=EXEC_CFG.tp_ticks,
            exec_sl_ticks=EXEC_CFG.sl_ticks,
            max_position=EXEC_CFG.max_position,
            max_spread_to_trade=RISK_CFG.max_spread_to_trade,
            max_trades_per_minute=RISK_CFG.max_trades_per_minute,
            max_consecutive_losses=RISK_CFG.max_consecutive_losses,
            max_daily_loss_ticks=RISK_CFG.max_daily_loss_ticks,
            decision_start_idx=decision_start_idx,
        )

        (entry_times, exit_times, sides, entry_prices, exit_prices, pnl_ticks,
         sizes, p_longs, p_shorts, opportunities, edges, reasons) = sim

        day_trades = []
        for i in range(len(entry_times)):
            day_trades.append(TradeRecord(
                date=date_str,
                entry_time_ns=int(entry_times[i]),
                exit_time_ns=int(exit_times[i]),
                side=int(sides[i]),
                entry_price=float(entry_prices[i]),
                exit_price=float(exit_prices[i]),
                size=int(sizes[i]),
                pnl_ticks=float(pnl_ticks[i]),
                exit_reason=EXIT_REASON_MAP.get(int(reasons[i]), "unknown"),
                p_long=float(p_longs[i]),
                p_short=float(p_shorts[i]),
                ev_long=float(opportunities[i]),
                ev_short=float(edges[i]),
            ))

        self.trade_log.extend(day_trades)
        return len(day_trades)

    def _simulate_day_py(self, df: pl.DataFrame, date_str: str, decision_start_idx: int = 0) -> int:
        ts, et, bp_a, ap_a, bs_a, as_a, p_a, s_a, sign_a, regime_a = self._arrays(df)
        N = len(ts)

        qs = QuoteState(); qt = QuoteTransition(); ta = TradeAccumulator()
        absorb = AbsorptionTracker(); motif = MotifTracker()
        detector = DecisionDetector(); fengine = FactorEngine(self.tick_size)
        risk = RiskManager()

        day_trades: list[TradeRecord] = []
        current_signal = 0
        pending_entry: Optional[TradeRecord] = None
        decision_count = 0

        for i in range(N):
            ts_ns = int(ts[i])
            etype = et[i]
            regime = str(regime_a[i]) if regime_a is not None else "mid"

            if etype == "Q":
                b = bp_a[i]; a = ap_a[i]
                bsz = int(bs_a[i]); asz = int(as_a[i])
                if np.isnan(b) or np.isnan(a):
                    continue
                qs.update(b, bsz, a, asz, ts_ns, self.tick_size)
                qt.classify(qs, self.tick_size)
                absorb.on_quote(qs, self.tick_size)
                motif.push_from_quote(qt, ts_ns)
                fengine.on_quote(qs, qt, ts_ns)
            elif etype == "T":
                pr = p_a[i]; sz = int(s_a[i])
                sgn = int(sign_a[i]) if not np.isnan(sign_a[i]) else 0
                if np.isnan(pr) or sz <= 0:
                    continue
                ta.on_trade(pr, sz, sgn, ts_ns)
                absorb.on_trade(sgn, sz)
                motif.push_from_trade(sgn, ts_ns)
                fengine.on_trade(sgn, sz, ts_ns)

            # ── exit check ──
            if risk.position.side != 0:
                should_exit, reason = risk.should_flatten(
                    ts_ns, qs.bid_px, qs.ask_px, qs.spread, current_signal
                )
                if should_exit:
                    exit_px = qs.bid_px if risk.position.side > 0 else qs.ask_px
                    entry_rec = pending_entry
                    pnl = risk.close_position(exit_px, ts_ns)
                    if entry_rec is not None:
                        entry_rec.exit_time_ns = ts_ns
                        entry_rec.exit_price = exit_px
                        entry_rec.pnl_ticks = pnl
                        entry_rec.exit_reason = reason
                        day_trades.append(entry_rec)
                        pending_entry = None

            # ── decision ──
            ms = motif.motif_net_buy(ts_ns) - motif.motif_net_sell(ts_ns)
            if not detector.should_decide(qs, qt, ta, ts_ns, ms):
                continue
            detector.mark_decided(ts_ns)
            current_decision_idx = decision_count
            decision_count += 1

            if not self.model._fitted:
                continue
            if current_decision_idx < decision_start_idx:
                current_signal = 0
                continue

            factors = fengine.compute(qs, ta, absorb, motif, ts_ns)
            p_long, p_short = self.model.predict_single(factors)
            opportunity, edge = compute_edge(p_long, p_short)

            # Edge-based entry: require both opportunity and directional edge
            if opportunity > EXEC_CFG.opportunity_threshold and edge > EXEC_CFG.edge_threshold:
                current_signal = 1
            elif opportunity > EXEC_CFG.opportunity_threshold and edge < -EXEC_CFG.edge_threshold:
                current_signal = -1
            else:
                current_signal = 0
                continue

            # gates
            if risk.position.side != 0:
                continue
            if not risk.cooldown_ok(ts_ns):
                continue
            if qs.spread / self.tick_size > 1.5:
                continue
            if factors.get("tight_spread_frac", 0) < EXEC_CFG.tight_spread_frac_min:
                continue
            if factors.get("vol_over_spread", 0) < EXEC_CFG.vol_over_spread_min:
                continue
            allowed, _ = risk.can_open(current_signal, qs.spread, ts_ns, regime)
            if not allowed:
                continue

            # ── aggressive entry ──
            entry_px = qs.ask_px if current_signal > 0 else qs.bid_px
            risk.open_position(current_signal, EXEC_CFG.max_position,
                               entry_px, ts_ns,
                               EXEC_CFG.tp_ticks, EXEC_CFG.sl_ticks,
                               bid_px=qs.bid_px, ask_px=qs.ask_px)

            pending_entry = TradeRecord(
                date=date_str, entry_time_ns=ts_ns, exit_time_ns=0,
                side=current_signal, entry_price=entry_px, exit_price=0.0,
                size=EXEC_CFG.max_position, pnl_ticks=0.0, exit_reason="",
                p_long=p_long, p_short=p_short, ev_long=opportunity, ev_short=edge,
            )

        # EOD flatten
        if risk.position.side != 0 and pending_entry is not None:
            exit_px = qs.bid_px if risk.position.side > 0 else qs.ask_px
            pnl = risk.close_position(exit_px, int(ts[-1]) if N else 0)
            pending_entry.exit_time_ns = int(ts[-1]) if N else 0
            pending_entry.exit_price = exit_px
            pending_entry.pnl_ticks = pnl
            pending_entry.exit_reason = "eod_flatten"
            day_trades.append(pending_entry)

        self.trade_log.extend(day_trades)
        return len(day_trades)

    # ──────────────────────────────────────

    def _print_summary(self):
        summary = self.summary_stats()
        if summary["trades"] == 0:
            print("\n  No trades executed.")
            return

        pnls = np.array([t.pnl_ticks for t in self.trade_log], dtype=np.float64)
        reasons: dict[str, list] = {}
        for t in self.trade_log:
            reasons.setdefault(t.exit_reason, []).append(t)

        print("\n" + "=" * 60)
        print("BACKTEST SUMMARY")
        print("=" * 60)
        print(f"  Capital:     ${EXEC_CFG.initial_capital:,.0f}  "
              f"(equity fraction: {EXEC_CFG.equity_fraction:.0%})")
        print(f"  Trades:      {summary['trades']}  "
              f"(long {summary['long_trades']} / short {summary['short_trades']})")
        print(f"  Win rate:    {summary['win_rate']:.2%}")
        print(f"  Total PnL:   {summary['total_pnl']:.1f} ticks  "
              f"(${summary['total_pnl_dollar']:,.2f})")
        print(f"  Avg PnL:     {summary['avg_pnl']:.3f} ticks  "
              f"(${summary['avg_pnl_dollar']:,.2f})")
        print(f"  Max DD:      {summary['max_dd']:.1f} ticks  "
              f"(${summary['max_dd_dollar']:,.2f})")
        print(f"  Sharpe:      {summary['sharpe']:.2f}")
        print(f"  Final equity: ${summary['final_equity']:,.2f}  "
              f"({summary['return_pct']:+.2f}%)")

        print(f"\n  {'reason':<18} {'count':>5} {'mean_pnl':>9} {'med_pnl':>8} "
              f"{'min_pnl':>8} {'max_pnl':>8} {'mean_hold_ms':>12}")
        print("  " + "-" * 74)
        for reason, trades in sorted(reasons.items()):
            pnl_arr = np.array([t.pnl_ticks for t in trades], dtype=np.float64)
            hold_arr = np.array([(t.exit_time_ns - t.entry_time_ns) / 1e6 for t in trades], dtype=np.float64)
            print(f"  {reason:<18} {len(trades):5d} {np.mean(pnl_arr):9.2f} "
                  f"{np.median(pnl_arr):8.2f} {np.min(pnl_arr):8.2f} "
                  f"{np.max(pnl_arr):8.2f} {np.mean(hold_arr):12.0f}")

        self._print_trade_tail_table()
        print("=" * 60)

    def summary_stats(self) -> dict:
        if not self.trade_log:
            return {
                "trades": 0,
                "long_trades": 0,
                "short_trades": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
                "avg_pnl": 0.0,
                "max_dd": 0.0,
                "sharpe": 0.0,
                "top_1pct_wr": 0.0,
                "total_pnl_dollar": 0.0,
                "avg_pnl_dollar": 0.0,
                "max_dd_dollar": 0.0,
                "final_equity": EXEC_CFG.initial_capital,
                "return_pct": 0.0,
            }

        pnls = np.array([t.pnl_ticks for t in self.trade_log], dtype=np.float64)
        pnls_dollar = np.array([t.pnl_dollar for t in self.trade_log], dtype=np.float64)
        total = float(pnls.sum())
        total_dollar = float(pnls_dollar.sum())
        n = len(pnls)
        wr = float((pnls > 0).mean())
        avg = float(total / n)
        avg_dollar = float(total_dollar / n)
        dd = float(self._max_drawdown(pnls))
        dd_dollar = float(self._max_drawdown(pnls_dollar))
        long_n = sum(1 for t in self.trade_log if t.side > 0)
        short_n = n - long_n
        sharpe = float((np.mean(pnls) / (np.std(pnls) + 1e-9)) * math.sqrt(252)) if n else 0.0
        edges = np.abs(np.array([t.p_long - t.p_short for t in self.trade_log], dtype=np.float64))
        top_n = max(1, int(math.ceil(n * 0.01)))
        top_idx = np.argsort(edges)[-top_n:]
        top_wr = float((pnls[top_idx] > 0).mean()) if len(top_idx) > 0 else 0.0

        final_equity = EXEC_CFG.initial_capital + total_dollar
        return_pct = total_dollar / EXEC_CFG.initial_capital * 100

        return {
            "trades": n,
            "long_trades": long_n,
            "short_trades": short_n,
            "win_rate": wr,
            "total_pnl": total,
            "avg_pnl": avg,
            "max_dd": dd,
            "sharpe": sharpe,
            "top_1pct_wr": top_wr,
            "total_pnl_dollar": total_dollar,
            "avg_pnl_dollar": avg_dollar,
            "max_dd_dollar": dd_dollar,
            "final_equity": final_equity,
            "return_pct": return_pct,
        }

    @staticmethod
    def _factor_series(factor_rows, key: str) -> np.ndarray:
        if isinstance(factor_rows, np.ndarray):
            return np.asarray(factor_rows[:, FACTOR_INDEX[key]], dtype=np.float64)
        return np.array([row.get(key, np.nan) for row in factor_rows], dtype=np.float64)

    @staticmethod
    def _directional_hits(edge: np.ndarray, y_long: np.ndarray, y_short: np.ndarray) -> np.ndarray:
        direction = np.sign(edge)
        hits = np.full(len(edge), np.nan, dtype=np.float64)
        long_mask = direction > 0
        short_mask = direction < 0
        hits[long_mask] = y_long[long_mask]
        hits[short_mask] = y_short[short_mask]
        return hits

    def _print_validation_top_tail(self, p_long: np.ndarray, p_short: np.ndarray,
                                   y_long: np.ndarray, y_short: np.ndarray):
        edge = p_long - p_short
        score = np.abs(edge)
        hits = self._directional_hits(edge, y_long, y_short)

        print("  Top-tail quality (validation, PnL uses current exec TP/SL proxy)")
        print(f"  {'bucket':<10} {'count':>8} {'win_rate':>10} {'mean_pnl':>10} "
              f"{'abs_edge':>10} {'long%':>8}")
        for frac, label in [(0.001, "top0.1%"),
                            (0.005, "top0.5%"),
                            (0.01, "top1%"),
                            (0.02, "top2%")]:
            row = self._tail_bucket_row(score, edge, hits, frac, use_trade_pnl=False)
            if row is None:
                continue
            print(f"  {label:<10} {row['count']:8d} {row['win_rate']:10.2%} "
                  f"{row['mean_pnl']:10.3f} {row['mean_abs_edge']:10.4f} "
                  f"{row['long_frac']:8.2%}")

    def _print_trade_tail_table(self):
        edge = np.array([t.p_long - t.p_short for t in self.trade_log], dtype=np.float64)
        score = np.abs(edge)
        hits = np.array([1.0 if t.pnl_ticks > 0 else 0.0 for t in self.trade_log], dtype=np.float64)

        print("\n  Top-tail quality (executed trades)")
        print(f"  {'bucket':<10} {'count':>8} {'win_rate':>10} {'mean_pnl':>10} "
              f"{'abs_edge':>10} {'long%':>8}")
        for frac, label in [(0.001, "top0.1%"),
                            (0.005, "top0.5%"),
                            (0.01, "top1%"),
                            (0.02, "top2%")]:
            row = self._tail_bucket_row(score, edge, hits, frac, use_trade_pnl=True)
            if row is None:
                continue
            print(f"  {label:<10} {row['count']:8d} {row['win_rate']:10.2%} "
                  f"{row['mean_pnl']:10.3f} {row['mean_abs_edge']:10.4f} "
                  f"{row['long_frac']:8.2%}")

    def _tail_bucket_row(self, score: np.ndarray, edge: np.ndarray, hits: np.ndarray,
                         frac: float, use_trade_pnl: bool) -> Optional[dict]:
        if len(score) == 0:
            return None
        n_take = max(1, int(math.ceil(len(score) * frac)))
        idx = np.argsort(score)[-n_take:]
        hit_vals = hits[idx]
        valid = ~np.isnan(hit_vals)
        if valid.sum() == 0:
            return None
        hit_vals = hit_vals[valid]
        edge_vals = edge[idx][valid]
        if use_trade_pnl:
            pnl_vals = np.array([self.trade_log[i].pnl_ticks for i in idx], dtype=np.float64)[valid]
        else:
            pnl_vals = np.where(hit_vals > 0.5, EXEC_CFG.tp_ticks, -EXEC_CFG.sl_ticks)
        return {
            "count": int(valid.sum()),
            "win_rate": float(hit_vals.mean()),
            "mean_pnl": float(np.mean(pnl_vals)),
            "mean_abs_edge": float(np.mean(np.abs(edge_vals))),
            "long_frac": float((edge_vals > 0).mean()),
        }

    @staticmethod
    def _print_calibration_table(name: str, proba: np.ndarray, y: np.ndarray, n_bins: int = 10):
        mask = ~np.isnan(y)
        if mask.sum() == 0:
            return
        p = proba[mask]
        actual = y[mask]

        print(f"\n  Calibration: {name}")
        print(f"  {'bin':<12} {'count':>8} {'pred_mean':>10} {'actual_hit':>11}")
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for i in range(n_bins):
            lo = edges[i]
            hi = edges[i + 1]
            if i == n_bins - 1:
                bin_mask = (p >= lo) & (p <= hi)
            else:
                bin_mask = (p >= lo) & (p < hi)
            if bin_mask.sum() == 0:
                continue
            print(f"  [{lo:0.1f},{hi:0.1f}{']' if i == n_bins - 1 else ')':<1} "
                  f"{int(bin_mask.sum()):8d} {float(np.mean(p[bin_mask])):10.4f} "
                  f"{float(np.mean(actual[bin_mask])):11.4f}")

    def _print_edge_bucket_table(self, p_long: np.ndarray, p_short: np.ndarray,
                                 y_long: np.ndarray, y_short: np.ndarray, n_bins: int = 10):
        edge = p_long - p_short
        hits = self._directional_hits(edge, y_long, y_short)
        valid = ~np.isnan(hits)
        if valid.sum() == 0:
            return

        valid_idx = np.where(valid)[0]
        sorted_idx = valid_idx[np.argsort(edge[valid])]
        buckets = [bucket for bucket in np.array_split(sorted_idx, n_bins) if len(bucket) > 0]

        print("\n  Edge buckets (validation)")
        print(f"  {'edge_range':<21} {'count':>8} {'mean_edge':>10} "
              f"{'long_wr':>9} {'short_wr':>9} {'dir_wr':>9}")
        for bucket in buckets:
            edge_vals = edge[bucket]
            long_mask = ~np.isnan(y_long[bucket])
            short_mask = ~np.isnan(y_short[bucket])
            long_wr = float(np.mean(y_long[bucket][long_mask])) if long_mask.sum() > 0 else float("nan")
            short_wr = float(np.mean(y_short[bucket][short_mask])) if short_mask.sum() > 0 else float("nan")
            dir_wr = float(np.mean(hits[bucket][~np.isnan(hits[bucket])]))
            print(f"  [{edge_vals.min(): .4f},{edge_vals.max(): .4f}] {len(bucket):8d} "
                  f"{float(np.mean(edge_vals)):10.4f} {self._fmt_rate(long_wr):>9} "
                  f"{self._fmt_rate(short_wr):>9} {self._fmt_rate(dir_wr):>9}")

    def _print_feature_stratification(self, name: str, values: np.ndarray,
                                      p_long: np.ndarray, p_short: np.ndarray,
                                      y_long: np.ndarray, y_short: np.ndarray,
                                      n_bins: int = 4):
        finite = np.isfinite(values)
        if finite.sum() == 0:
            return

        edge = p_long - p_short
        opp = p_long + p_short
        hits = self._directional_hits(edge, y_long, y_short)

        sorted_idx = np.where(finite)[0][np.argsort(values[finite])]
        buckets = [bucket for bucket in np.array_split(sorted_idx, n_bins) if len(bucket) > 0]

        print(f"\n  Gate stratification: {name} "
              f"(opp>{EXEC_CFG.opportunity_threshold:.3f}, |edge|>{EXEC_CFG.edge_threshold:.3f})")
        print(f"  {'range':<21} {'count':>8} {'pass_n':>8} {'pass%':>8} "
              f"{'gate_wr':>9} {'abs_edge':>10}")
        for bucket in buckets:
            gate_mask = ((opp[bucket] > EXEC_CFG.opportunity_threshold) &
                         (np.abs(edge[bucket]) > EXEC_CFG.edge_threshold))
            pass_idx = bucket[gate_mask]
            pass_hits = hits[pass_idx]
            pass_valid = ~np.isnan(pass_hits)
            gate_wr = float(np.mean(pass_hits[pass_valid])) if pass_valid.sum() > 0 else float("nan")
            abs_edge = float(np.mean(np.abs(edge[pass_idx]))) if len(pass_idx) > 0 else float("nan")
            print(f"  [{values[bucket].min(): .4f},{values[bucket].max(): .4f}] {len(bucket):8d} "
                  f"{len(pass_idx):8d} {len(pass_idx) / max(len(bucket), 1):8.2%} "
                  f"{self._fmt_rate(gate_wr):>9} {self._fmt_float(abs_edge):>10}")

    @staticmethod
    def _fmt_rate(value: float) -> str:
        if np.isnan(value):
            return "   n/a"
        return f"{value:7.2%}"

    @staticmethod
    def _fmt_float(value: float) -> str:
        if np.isnan(value):
            return "n/a"
        return f"{value:0.4f}"

    @staticmethod
    def _max_drawdown(pnls):
        cum = peak = dd = 0.0
        for p in pnls:
            cum += p
            if cum > peak:
                peak = cum
            if peak - cum > dd:
                dd = peak - cum
        return dd

    def save_trade_log(self, path: str):
        if not self.trade_log:
            return
        rows = [{
            "date": t.date,
            "entry_time_ns": t.entry_time_ns,
            "exit_time_ns": t.exit_time_ns,
            "side": t.side,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "size": t.size,
            "pnl_ticks": t.pnl_ticks,
            "exit_reason": t.exit_reason,
            "p_long": t.p_long,
            "p_short": t.p_short,
            "ev_long": t.ev_long,
            "ev_short": t.ev_short,
        } for t in self.trade_log]
        df = pl.DataFrame(rows)
        if path.lower().endswith(".parquet"):
            df.write_parquet(path)
        else:
            df.write_csv(path)
