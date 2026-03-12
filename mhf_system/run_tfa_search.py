#!/usr/bin/env python3
"""
TFA Hyperparameter Search (Tree-structured Parzen Estimator)
for the MHF backtest system.

Uses Optuna TPE sampler with a polars-backed dataset cache and persists the
full search trace for later inspection.
"""
import argparse
import json
import math
import sys
import warnings
from datetime import datetime
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import polars as pl

try:
    import optuna
    from optuna.samplers import TPESampler
except ImportError:
    print("Optuna not installed. Run: pip install optuna")
    sys.exit(1)

from strategy.mhf_system.backtest import Backtester
from strategy.mhf_system.config import (
    PROJECT_ROOT, DATA_DIR_QUOTES, DATA_DIR_TRADES,
    FACTOR_CFG, LABEL_CFG, EXEC_CFG, TICK_SIZE,
)
from strategy.mhf_system.data_loader import (
    load_parquet_dir, clean_quotes, clean_trades,
    sign_trades, build_event_stream,
)
from strategy.mhf_system.factors import FACTOR_NAMES
from strategy.mhf_system.labels import compute_labels_at_decisions
from strategy.mhf_system.model import DualHeadModel, prepare_features, compute_edge


def _grid(low: float, high: float, step: float) -> list[float]:
    n = int(round((high - low) / step))
    return [round(low + i * step, 6) for i in range(n + 1)]


def _round_to_step(value: float, step: float = 0.25) -> float:
    return round(round(value / step) * step, 6)


def _effective_params(params: dict) -> dict:
    effective = dict(params)
    tp_ticks = float(effective["tp_ticks"])
    if "sl_ticks" not in effective:
        # Fallback (should not happen with suggest_params)
        effective["sl_ticks"] = _round_to_step(tp_ticks, 0.25)
    return effective


# Quantile grids removed — see suggest_params() for direct absolute threshold search.


def _finite_quantile(values: np.ndarray, q: float, fallback: float = 0.0) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(fallback)
    return float(np.quantile(arr, float(q)))


def calibrate_quantile_gates(model: DualHeadModel, X_train, params: dict) -> dict:
    """Resolve train-set quantile targets into absolute exec thresholds."""
    p_long, p_short = model.predict(X_train)
    opportunity, edge = compute_edge(p_long, p_short)
    resolved = {
        "opportunity_threshold": _finite_quantile(
            opportunity,
            params["opportunity_quantile"],
            fallback=EXEC_CFG.opportunity_threshold,
        ),
        "edge_threshold": _finite_quantile(
            np.abs(edge),
            params["edge_quantile"],
            fallback=EXEC_CFG.edge_threshold,
        ),
    }
    return resolved


# ───────────────────────────────────────────────
# Cached Backtester — reuses pre-loaded events
# ───────────────────────────────────────────────

class CachedBacktester(Backtester):
    """Backtester that reuses a pre-loaded polars DataFrame."""

    def __init__(self, events: pl.DataFrame, **kwargs):
        super().__init__(**kwargs)
        self._cached_events = events

    def _load_events(self) -> pl.DataFrame:
        return self._cached_events


# ───────────────────────────────────────────────
# Multi-level trial cache
# ───────────────────────────────────────────────

class TrialCache:
    """
    Caches intermediate results across Optuna trials.

    Level 0: Day numpy arrays (always cached — loaded once from polars)
    Level 1: State machine output, keyed by factor params
    Level 2: Dataset (X, labels), keyed by (factor + label) params
    """

    def __init__(self, events: pl.DataFrame, tick_size: float = TICK_SIZE):
        self.events = events
        self.tick_size = tick_size
        self._dates = events["date"].unique().sort().to_list()
        self._day_arrays: dict = {}
        self._factor_key = None
        self._sm_cache: dict = {}
        self._dataset_key = None
        self._X = None
        self._labels = None
        self._factor_rows = None
        self._decision_meta = None
        self._sm_hits = 0
        self._sm_misses = 0
        self._ds_hits = 0
        self._ds_misses = 0
        self._prepare_day_arrays()

    def _prepare_day_arrays(self):
        """Pre-extract numpy arrays per day (polars → numpy, done once)."""
        for date in self._dates:
            df = self.events.filter(pl.col("date") == date)
            self._day_arrays[str(date)] = Backtester._arrays(df)

    def get_dataset(self, fkey: tuple, lkey: tuple):
        """
        Return (X, labels, factor_rows).
        Reuses cached state machine output when factor params haven't changed.
        """
        full_key = (fkey, lkey)

        # Level 2: full dataset reusable
        if full_key == self._dataset_key:
            self._ds_hits += 1
            return self._X, self._labels, self._factor_rows, self._decision_meta
        self._ds_misses += 1

        # Level 1: state machine (depends only on factor params)
        if fkey != self._factor_key:
            self._sm_misses += 1
            self._sm_cache = {}
            for date_str, arrays in self._day_arrays.items():
                ts, et, bp, ap, bs, as_, p, s, sign, _ = arrays
                fr, didx, is_q = Backtester._run_sm(
                    ts, et, bp, ap, bs, as_, p, s, sign, self.tick_size
                )
                self._sm_cache[date_str] = (fr, didx, is_q)
            self._factor_key = fkey
        else:
            self._sm_hits += 1

        # Recompute labels (LABEL_CFG must already be set by caller)
        factor_blocks = []
        all_labels: dict[str, list] = {}
        meta_parts = []
        for date_str, arrays in self._day_arrays.items():
            ts, bp, ap, regime_a = arrays[0], arrays[2], arrays[3], arrays[9]
            fr, didx, is_q = self._sm_cache[date_str]
            if len(didx) == 0:
                continue
            lab = compute_labels_at_decisions(ts, bp, ap, didx, self.tick_size, is_q)
            factor_blocks.append(fr)
            meta_parts.append(
                Backtester._decision_meta(date_str, didx, regime_a, bp, ap, self.tick_size)
            )
            for k, v in lab.items():
                all_labels.setdefault(k, []).append(v)

        factor_matrix = (
            np.vstack(factor_blocks)
            if factor_blocks else
            np.zeros((0, len(FACTOR_NAMES)), dtype=np.float64)
        )
        X = prepare_features(factor_matrix)
        labels = {k: np.concatenate(v) for k, v in all_labels.items()}
        decision_meta = Backtester._concat_decision_meta(meta_parts)

        self._dataset_key = full_key
        self._X = X
        self._labels = labels
        self._factor_rows = factor_matrix
        self._decision_meta = decision_meta
        return X, labels, factor_matrix, decision_meta

    def stats(self) -> str:
        return (f"SM hits/miss={self._sm_hits}/{self._sm_misses}, "
                f"DS hits/miss={self._ds_hits}/{self._ds_misses}")


# ───────────────────────────────────────────────
# Search space
# ───────────────────────────────────────────────

def suggest_params(trial: optuna.Trial) -> dict:
    """Define TPE search space.

    Thresholds are searched as absolute values (not quantiles) so the
    ranges stay stable regardless of training-set size.
    """
    tp = trial.suggest_categorical('tp_ticks', [ 7.0,9.0,12.0])
    params = {
        # Direct absolute thresholds — fine-grained continuous search
        'edge_threshold': trial.suggest_float(
            'edge_threshold', 1.1, 1.6, step=0.01),
        'opportunity_threshold': trial.suggest_float(
            'opportunity_threshold', 0.76, 0.90, step=0.01),
        'tight_spread_frac_min': trial.suggest_float(
            'tight_spread_frac_min', 0.40, 0.60, step=0.05),
        # Aligned label / execution risk — larger TP to amortise spread
        'tp_ticks': tp,
        # SL <= TP: lose less than or equal to what you win
        'sl_ticks': trial.suggest_float('sl_ticks', tp-2.5, tp, step=0.5),
        'horizon_s': trial.suggest_categorical('horizon_s', [3.5,5.5,7.5,9.5]),
        'cooldown_s': trial.suggest_float(
            'cooldown_s', 1.0, 2.5, step=0.5),
        # Factor (EMA half-lives)
        'ema_fast_ms': trial.suggest_float(
            'ema_fast_ms', 100, 400, step=50),
        'ema_mid_ms': trial.suggest_float(
            'ema_mid_ms', 700, 1600, step=100),
        'ema_slow_ms': trial.suggest_float(
            'ema_slow_ms', 3000, 5000, step=250),
        # Recency weighting — halflife in days (0 = uniform)
        'recency_halflife_days': trial.suggest_categorical(
            'recency_halflife_days', [0.0, 3.0, 5.0, 7.0]),
    }
    return _effective_params(params)


def apply_params(params: dict):
    """Write suggested params into global config singletons."""
    if 'edge_threshold' in params:
        EXEC_CFG.edge_threshold = params['edge_threshold']
    if 'opportunity_threshold' in params:
        EXEC_CFG.opportunity_threshold = params['opportunity_threshold']
    EXEC_CFG.tight_spread_frac_min = params['tight_spread_frac_min']
    EXEC_CFG.tp_ticks = params['tp_ticks']
    EXEC_CFG.sl_ticks = params['sl_ticks']
    EXEC_CFG.max_hold_s = params['horizon_s']
    EXEC_CFG.cooldown_s = params['cooldown_s']
    LABEL_CFG.default_horizon_s = params['horizon_s']
    LABEL_CFG.horizons_s = [params['horizon_s']]
    LABEL_CFG.tp_ticks = params['tp_ticks']
    LABEL_CFG.sl_ticks = params['sl_ticks']
    FACTOR_CFG.ema_fast_ms = params['ema_fast_ms']
    FACTOR_CFG.ema_mid_ms = params['ema_mid_ms']
    FACTOR_CFG.ema_slow_ms = params['ema_slow_ms']


def _factor_key(params: dict) -> tuple:
    return (params['ema_fast_ms'], params['ema_mid_ms'], params['ema_slow_ms'])


def _label_key(params: dict) -> tuple:
    return (params['horizon_s'], params['tp_ticks'], params['sl_ticks'])


# ───────────────────────────────────────────────
# Objective functions (low-noise options)
# ───────────────────────────────────────────────

OBJECTIVES = {
    'val_auc':   'Mean validation AUC (lowest noise)',
    'brier':     'Neg mean Brier score (low noise)',
    'val_pnl':   'Validation-period total PnL (trade-aligned)',
    'val_sharpe': 'Validation-period Sharpe (trade-aligned)',
    'trade_composite': 'Validation PnL + Sharpe, with AUC as tie-breaker',
    'legacy_composite': 'Weighted AUC + Brier + Sharpe (legacy)',
}
FAILED_SCORE = -1e12
TRADE_OBJECTIVES = {"val_pnl", "val_sharpe", "trade_composite"}


def compute_objective(metrics: dict, summary: dict, mode: str) -> float:
    """Compute objective. Higher = better."""
    long_auc = metrics.get('long_auc', 0.5)
    short_auc = metrics.get('short_auc', 0.5)
    mean_auc = (long_auc + short_auc) / 2

    long_brier = metrics.get('long_brier', 0.25)
    short_brier = metrics.get('short_brier', 0.25)
    mean_brier = (long_brier + short_brier) / 2

    sharpe = summary.get('sharpe', 0.0)
    total_pnl = summary.get('total_pnl', 0.0)
    n_trades = summary.get('trades', 0)

    if mode == 'val_auc':
        return mean_auc
    elif mode == 'brier':
        return -mean_brier       # lower Brier → higher score
    elif mode == 'val_pnl':
        return total_pnl if n_trades >= 5 else -1000.0 + n_trades
    elif mode == 'val_sharpe':
        if n_trades < 5:
            return -1000.0 + n_trades
        return sharpe if total_pnl > 0 else sharpe - 250.0
    elif mode == 'trade_composite':
        if n_trades < 5:
            return -1000.0 + n_trades
        sharpe_bonus = 25.0 * max(-5.0, min(5.0, sharpe))
        auc_bonus = 10.0 * max(0.0, mean_auc - 0.5)
        loss_penalty = -250.0 if total_pnl <= 0 else 0.0
        return total_pnl + sharpe_bonus + auc_bonus + loss_penalty
    elif mode == 'legacy_composite':
        auc_score = (mean_auc - 0.5) * 2               # [0, 1]
        brier_score = 1.0 - mean_brier / 0.25           # [0, 1]
        sharpe_norm = max(-2, min(2, sharpe)) / 2        # [-1, 1]
        trade_penalty = 0.0 if n_trades >= 10 else -0.05 * (10 - n_trades)
        if n_trades == 0:
            # No simulation or no trades — model metrics only
            return 0.6 * auc_score + 0.4 * brier_score + trade_penalty
        return (0.4 * auc_score + 0.3 * brier_score
                + 0.3 * sharpe_norm + trade_penalty)
    raise ValueError(f"Unknown objective mode: {mode}")


# ───────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TFA (TPE) Hyperparameter Search for MHF Backtest")
    parser.add_argument("--n-files", type=int, default=None,
                        help="Limit parquet files (days) to load")
    parser.add_argument("--n-trials", type=int, default=2,
                        help="Number of Optuna trials")
    parser.add_argument("--model-type", type=str, default="auto",
                        choices=["offline_lgbm", "logistic", "denoised_linear", "auto"])
    parser.add_argument("--objective", type=str, default="trade_composite",
                        choices=list(OBJECTIVES.keys()),
                        help="Objective metric (default: trade_composite)")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--quotes-dir", type=str, default=str(DATA_DIR_QUOTES))
    parser.add_argument("--trades-dir", type=str, default=str(DATA_DIR_TRADES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sim", action="store_true",
                        help="Skip trade simulation (model metrics only)")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(PROJECT_ROOT / "strategy" / "mhf_system" / "search_runs"),
        help="Directory for saving full search logs",
    )
    args = parser.parse_args()

    # Save base configs for restore
    base_factor = asdict(FACTOR_CFG)
    base_label = asdict(LABEL_CFG)
    base_exec = asdict(EXEC_CFG)

    def restore_configs():
        for k, v in base_factor.items():
            setattr(FACTOR_CFG, k, v)
        for k, v in base_label.items():
            setattr(LABEL_CFG, k, v)
        for k, v in base_exec.items():
            setattr(EXEC_CFG, k, v)

    run_id = datetime.now().strftime("tfa_%Y%m%d_%H%M%S")
    run_dir = Path(args.results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    trials_jsonl = run_dir / "trials.ndjson"
    summary_json = run_dir / "summary.json"
    best_json = run_dir / "best_trial.json"
    metadata_json = run_dir / "metadata.json"

    metadata_json.write_text(json.dumps({
        "run_id": run_id,
        "args": vars(args),
        "base_factor_cfg": base_factor,
        "base_label_cfg": base_label,
        "base_exec_cfg": base_exec,
        "started_at": datetime.now().isoformat(),
    }, indent=2))

    # ── Load data once (polars-accelerated) ──
    print("=" * 60)
    print("TFA HYPERPARAMETER SEARCH (Tree-structured Parzen Estimator)")
    print("=" * 60)
    print(f"  Quotes:    {args.quotes_dir}")
    print(f"  Trades:    {args.trades_dir}")
    print(f"  Objective: {args.objective} — {OBJECTIVES[args.objective]}")
    print(f"  Trials:    {args.n_trials}")
    print(f"  Model:     {args.model_type}")
    print("  Gates:     absolute thresholds (direct TPE search)")
    print(f"  Simulate:  {'yes' if not args.skip_sim else 'no (model metrics only)'}")
    print(f"  Run dir:   {run_dir}")
    print()
    print("Loading data with polars …")

    lf_q = load_parquet_dir(args.quotes_dir, args.n_files)
    lf_t = load_parquet_dir(args.trades_dir, args.n_files)
    q_clean = clean_quotes(lf_q)
    t_clean = clean_trades(lf_t)
    t_signed = sign_trades(t_clean, q_clean)
    events = build_event_stream(q_clean, t_signed)

    n_events = len(events)
    n_days = events["date"].n_unique()
    print(f"  Events: {n_events:,} across {n_days} day(s)")
    print(f"  Pre-caching day arrays …")

    cache = TrialCache(events, TICK_SIZE)
    print(f"  Ready.\n")

    # ── Trial function ──
    def trial_fn(trial: optuna.Trial) -> float:
        restore_configs()
        params = suggest_params(trial)
        apply_params(params)

        fk = _factor_key(params)
        lk = _label_key(params)
        h_s = params['horizon_s']
        label_long = f"Y_ft_long_{h_s:g}s"
        label_short = f"Y_ft_short_{h_s:g}s"

        try:
            X, labels, factor_rows, decision_meta = cache.get_dataset(fk, lk)

            if label_long not in labels or label_short not in labels:
                return FAILED_SCORE

            X_model, labels_model, _, meta_model, model_mask = Backtester.filter_model_dataset(
                X, labels, factor_rows, decision_meta,
                label_name=label_long,
                label_short_name=label_short,
                tradable_only=True,
            )

            # Train model
            model = DualHeadModel(args.model_type)
            n = X_model.shape[0]
            split = int(n * args.train_frac)
            if split < 100 or n - split < 50:
                return FAILED_SCORE

            Xt = X_model.iloc[:split] if hasattr(X_model, "iloc") else X_model[:split]
            Xv = X_model.iloc[split:] if hasattr(X_model, "iloc") else X_model[split:]
            ylt = labels_model[label_long][:split]
            ylv = labels_model[label_long][split:]
            yst = labels_model[label_short][:split]
            ysv = labels_model[label_short][split:]

            # Recency sample weights (exponential decay, newest=1.0)
            halflife_days = params.get('recency_halflife_days', 0.0)
            sw = None
            if halflife_days > 0 and n_days > 1:
                samples_per_day = max(split / (n_days * args.train_frac), 1.0)
                halflife_samples = halflife_days * samples_per_day
                age = np.arange(split, dtype=np.float64)[::-1]  # oldest first
                sw = np.exp(-age * np.log(2) / max(halflife_samples, 1.0))

            metrics = model.fit(Xt, ylt, yst, Xv, ylv, ysv, sample_weights=sw)

            # Thresholds already applied by apply_params (absolute, no calibration)
            resolved_params = dict(params)

            # Simulate trades (optional)
            summary = {
                'trades': 0, 'sharpe': 0.0,
                'win_rate': 0.0, 'total_pnl': 0.0, 'avg_pnl': 0.0,
            }
            eval_plan = Backtester.validation_start_by_date(meta_model, split)#### ！！！
            if not args.skip_sim:
                if not eval_plan:
                    return FAILED_SCORE
                bt = CachedBacktester(
                    events=events,
                    quotes_dir=args.quotes_dir,
                    trades_dir=args.trades_dir,
                    n_files=args.n_files,
                    model_type=args.model_type,
                )
                bt.model = model
                bt.simulate(verbose=False, decision_start_by_date=eval_plan)
                summary = bt.summary_stats()

            objective_mode = args.objective
            if args.skip_sim and objective_mode in TRADE_OBJECTIVES:
                objective_mode = 'legacy_composite'
            score = compute_objective(metrics, summary, objective_mode)

            # Log attributes for reporting
            trial.set_user_attr('trades', summary.get('trades', 0))
            trial.set_user_attr('win_rate', summary.get('win_rate', 0.0))
            trial.set_user_attr('total_pnl', summary.get('total_pnl', 0.0))
            trial.set_user_attr('total_pnl_dollar', summary.get('total_pnl_dollar', 0.0))
            trial.set_user_attr('final_equity', summary.get('final_equity', 0.0))
            trial.set_user_attr('return_pct', summary.get('return_pct', 0.0))
            trial.set_user_attr('sharpe', summary.get('sharpe', 0.0))
            trial.set_user_attr('long_auc', metrics.get('long_auc', 0.5))
            trial.set_user_attr('short_auc', metrics.get('short_auc', 0.5))
            trial.set_user_attr('objective_mode_used', objective_mode)
            trial.set_user_attr('model_rows', n)
            trial.set_user_attr('raw_rows', int(len(factor_rows)))
            trial.set_user_attr('tradable_rows', int(model_mask.sum()))
            trial.set_user_attr('resolved_thresholds', {
                'edge_threshold': round(params['edge_threshold'], 6),
                'opportunity_threshold': round(params['opportunity_threshold'], 6),
            })
            if eval_plan:
                first_eval_date = next(iter(eval_plan.keys()))
                trial.set_user_attr('eval_start', {
                    'date': first_eval_date,
                    'decision_local_idx': eval_plan[first_eval_date],
                })
            trial.set_user_attr('param_summary', {
                k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in resolved_params.items()
            })
            return score

        except Exception as e:
            warnings.warn(f"Trial {trial.number} failed: {e}")
            return FAILED_SCORE

    # ── Create study ──
    sampler = TPESampler(
        seed=args.seed,
        n_startup_trials=min(10, max(3, args.n_trials // 3)),
    )
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        study_name='mhf_tfa',
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # ── Run trials ──
    print("─" * 60)
    print("RUNNING TRIALS")
    print("─" * 60)

    def format_param_summary(params: dict) -> str:
        params = _effective_params(params)
        edge_t = params.get('edge_threshold', float('nan'))
        opp_t = params.get('opportunity_threshold', float('nan'))
        return (
            f"edge={edge_t:.3f} "
            f"opp={opp_t:.3f} "
            f"tp/sl={params['tp_ticks']:.2f}/{params['sl_ticks']:.2f} "
            f"h={params['horizon_s']:.1f}s "
            f"ema={params['ema_fast_ms']:.0f}/{params['ema_mid_ms']:.0f}/{params['ema_slow_ms']:.0f}"
        )

    def serialize_trial(trial) -> dict:
        return {
            "trial": trial.number,
            "score": trial.value,
            "state": str(trial.state),
            "params": trial.params,
            "user_attrs": dict(trial.user_attrs),
        }

    for i in range(args.n_trials):
        study.optimize(trial_fn, n_trials=1)
        t = study.trials[-1]
        b = study.best_trial
        with trials_jsonl.open("a") as fh:
            fh.write(json.dumps(serialize_trial(t)) + "\n")
        print(
            f"  [{i + 1:3d}/{args.n_trials}] "
            f"score={t.value:+.4f}  "
            f"val_trades={t.user_attrs.get('trades', '?'):>4}  "
            f"val_wr={t.user_attrs.get('win_rate', 0):5.1%}  "
            f"val_pnl={t.user_attrs.get('total_pnl', 0):>7.1f}  "
            f"${t.user_attrs.get('total_pnl_dollar', 0):>+10,.2f}  "
            f"auc=({t.user_attrs.get('long_auc', 0):.3f}/"
            f"{t.user_attrs.get('short_auc', 0):.3f})  "
            f"params=[{format_param_summary(t.user_attrs.get('param_summary', t.params))}]  "
            f"│ best={b.value:+.4f} (#{b.number})"
        )

    # ── Results ──
    print(f"\n{'=' * 60}")
    print("SEARCH RESULTS")
    print(f"{'=' * 60}")
    print(f"  Cache efficiency: {cache.stats()}")

    best = study.best_trial
    print(f"\n  Best trial #{best.number}  (score: {best.value:.4f})")
    print(f"    Validation trades: {best.user_attrs.get('trades', '?')}")
    print(f"    Validation win rate:  {best.user_attrs.get('win_rate', 0):.2%}")
    print(f"    Validation total PnL: {best.user_attrs.get('total_pnl', 0):.1f} ticks  "
          f"(${best.user_attrs.get('total_pnl_dollar', 0):,.2f})")
    print(f"    Validation Sharpe:    {best.user_attrs.get('sharpe', 0):.2f}")
    print(f"    Final equity:         ${best.user_attrs.get('final_equity', 0):,.2f}  "
          f"({best.user_attrs.get('return_pct', 0):+.2f}%)")
    print(f"    Capital:              ${EXEC_CFG.initial_capital:,.0f} × "
          f"{EXEC_CFG.equity_fraction:.0%} exposure")
    print(f"    AUC:       long={best.user_attrs.get('long_auc', 0):.4f}  "
          f"short={best.user_attrs.get('short_auc', 0):.4f}")
    print(f"    Tradable rows: {best.user_attrs.get('tradable_rows', '?')} "
          f"/ raw {best.user_attrs.get('raw_rows', '?')}")
    if 'eval_start' in best.user_attrs:
        eval_start = best.user_attrs['eval_start']
        print(f"    Validation starts at: {eval_start['date']} "
              f"(decision #{eval_start['decision_local_idx']})")

    print(f"\n  Best parameters:")
    best_params = best.user_attrs.get('param_summary', _effective_params(best.params))
    for k, v in best_params.items():
        print(f"    {k:30s} = {v:g}" if isinstance(v, float) else
              f"    {k:30s} = {v}")
    if 'edge_threshold' in best_params and 'opportunity_threshold' in best_params:
        print("\n  Reproduction note:")
        print("    Use the resolved absolute thresholds below in run_backtest/run_paper.")
        print(f"    --edge-threshold {best_params['edge_threshold']:.6f} "
              f"--opportunity-threshold {best_params['opportunity_threshold']:.6f}")

    # Top-5 summary (polars)
    rows = []
    for t in study.trials:
        if t.value is not None and t.value > FAILED_SCORE / 10:
            row = {'trial': t.number, 'score': round(t.value, 4)}
            row.update({
                f"param_{k}": round(v, 6) if isinstance(v, float) else v
                for k, v in t.params.items()
            })
            resolved = t.user_attrs.get('resolved_thresholds', {})
            row.update({
                f"resolved_{k}": round(v, 6) if isinstance(v, float) else v
                for k, v in resolved.items()
            })
            row.update({
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in t.user_attrs.items()
                if not isinstance(v, dict)
            })
            rows.append(row)
    if rows:
        df = pl.DataFrame(rows)
        top = df.sort('score', descending=True).head(5)
        df.write_csv(run_dir / "trials.csv")
        df.write_parquet(run_dir / "trials.parquet")
        print(f"\n  Top 5 trials:")
        with pl.Config(tbl_rows=5, tbl_cols=8, fmt_float="mixed",
                       fmt_str_lengths=40):
            print(top)

    best_json.write_text(json.dumps(serialize_trial(best), indent=2))
    summary_json.write_text(json.dumps({
        "run_id": run_id,
        "objective": args.objective,
        "model_type": args.model_type,
        "n_trials": args.n_trials,
        "best_trial": serialize_trial(best),
        "cache_stats": cache.stats(),
        "completed_at": datetime.now().isoformat(),
    }, indent=2))

    try:
        import pickle
        with open(run_dir / "study.pkl", "wb") as fh:
            pickle.dump(study, fh)
    except Exception as exc:
        warnings.warn(f"Failed to pickle study: {exc}")

    restore_configs()
    print("\nDone.")


if __name__ == "__main__":
    main()
