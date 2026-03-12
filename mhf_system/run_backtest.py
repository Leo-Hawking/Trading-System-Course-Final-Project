#!/usr/bin/env python3
"""
Run backtest: generate dataset, train model, simulate trading.

Usage:
    source ~/baseChain/defi/bin/activate
    python -m strategy.mhf_system.run_backtest [options]

Options:
    --n-files N       Number of parquet files to load (default: all)
    --model-type STR  "offline_lgbm", "online_lgbm", "online_linear", "logistic", or "auto" (default: auto)
    --save-model PATH Save trained model to file
    --save-trades PATH Save trade log to CSV or parquet by suffix
    --label LABEL     Label to train on (default: Y_ft_long_2s)
    --train-frac F    Train/val split (default: 0.7)
"""
import argparse
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from strategy.mhf_system.backtest import Backtester
from strategy.mhf_system.model import evaluate_factors_vs_labels
from strategy.mhf_system.config import DATA_DIR_QUOTES, DATA_DIR_TRADES, FACTOR_CFG, LABEL_CFG, EXEC_CFG


GRID_SPECS = {
    "edge_threshold": ("exec", "edge_threshold", float),
    "opportunity_threshold": ("exec", "opportunity_threshold", float),
    "tight_spread_frac_min": ("exec", "tight_spread_frac_min", float),
    "vol_over_spread_min": ("exec", "vol_over_spread_min", float),
    "max_hold_s": ("exec", "max_hold_s", float),
    "cooldown_s": ("exec", "cooldown_s", float),
    "exec_tp_ticks": ("exec", "tp_ticks", float),
    "exec_sl_ticks": ("exec", "sl_ticks", float),
    "label_horizon_s": ("label", "default_horizon_s", float),
    "label_tp_ticks": ("label", "tp_ticks", float),
    "label_sl_ticks": ("label", "sl_ticks", float),
    "ema_fast_ms": ("factor", "ema_fast_ms", float),
    "ema_mid_ms": ("factor", "ema_mid_ms", float),
    "ema_slow_ms": ("factor", "ema_slow_ms", float),
}


def _parse_grid_values(raw, caster):
    if raw is None:
        return [None]
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        return [None]
    return [caster(part) for part in parts]


def _restore_configs(base_factor, base_label, base_exec):
    for key, value in base_factor.items():
        setattr(FACTOR_CFG, key, value)
    for key, value in base_label.items():
        setattr(LABEL_CFG, key, value)
    for key, value in base_exec.items():
        setattr(EXEC_CFG, key, value)


def _apply_overrides(overrides):
    for arg_name, value in overrides.items():
        cfg_kind, field_name, _ = GRID_SPECS[arg_name]
        cfg = FACTOR_CFG if cfg_kind == "factor" else LABEL_CFG if cfg_kind == "label" else EXEC_CFG
        setattr(cfg, field_name, value)
        if arg_name == "label_horizon_s":
            LABEL_CFG.horizons_s = [value]


def _format_value(value):
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _build_run_specs(args, default_label, default_label_short):
    grids = {}
    varying = []
    for arg_name, (_, _, caster) in GRID_SPECS.items():
        values = _parse_grid_values(getattr(args, arg_name), caster)
        grids[arg_name] = values
        if not (len(values) == 1 and values[0] is None):
            varying.append(arg_name)

    if not varying:
        return [{
            "name": "run_1",
            "overrides": {},
            "label": args.label,
            "label_short": args.label_short,
        }]

    run_specs = []
    for idx, combo in enumerate(product(*[grids[name] for name in varying]), start=1):
        overrides = {
            name: value
            for name, value in zip(varying, combo)
            if value is not None
        }
        label = args.label
        label_short = args.label_short
        if "label_horizon_s" in overrides:
            suffix = f"_{overrides['label_horizon_s']:g}s"
            if args.label == default_label:
                label = f"Y_ft_long{suffix}"
            if args.label_short == default_label_short:
                label_short = f"Y_ft_short{suffix}"
        name = ", ".join(f"{key}={_format_value(value)}" for key, value in overrides.items()) or f"run_{idx}"
        run_specs.append({
            "name": name,
            "overrides": overrides,
            "label": label,
            "label_short": label_short,
        })
    return run_specs


def main():
    parser = argparse.ArgumentParser(description="MHF Backtest Runner")
    default_label = "Y_ft_long_2s"
    default_label_short = "Y_ft_short_2s"
    parser.add_argument("--n-files", type=int, default=None,
                        help="Limit number of parquet files to load")
    parser.add_argument("--model-type", type=str, default="auto",
                        choices=["offline_lgbm", "logistic", "denoised_linear", "auto"])
    parser.add_argument("--save-model", type=str, default=None)
    parser.add_argument("--save-trades", type=str, default=None)
    parser.add_argument("--label", type=str, default=default_label)
    parser.add_argument("--label-short", type=str, default=default_label_short)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--quotes-dir", type=str, default=str(DATA_DIR_QUOTES))
    parser.add_argument("--trades-dir", type=str, default=str(DATA_DIR_TRADES))
    parser.add_argument("--edge-threshold", type=str, default=None,
                        help="Single value or comma grid, e.g. 0.05,0.10,0.15")
    parser.add_argument("--opportunity-threshold", type=str, default=None)
    parser.add_argument("--tight-spread-frac-min", type=str, default=None)
    parser.add_argument("--vol-over-spread-min", type=str, default=None)
    parser.add_argument("--max-hold-s", type=str, default=None)
    parser.add_argument("--cooldown-s", type=str, default=None)
    parser.add_argument("--exec-tp-ticks", type=str, default=None)
    parser.add_argument("--exec-sl-ticks", type=str, default=None)
    parser.add_argument("--label-horizon-s", type=str, default=None)
    parser.add_argument("--label-tp-ticks", type=str, default=None)
    parser.add_argument("--label-sl-ticks", type=str, default=None)
    parser.add_argument("--ema-fast-ms", type=str, default=None)
    parser.add_argument("--ema-mid-ms", type=str, default=None)
    parser.add_argument("--ema-slow-ms", type=str, default=None)
    args = parser.parse_args()

    base_factor = asdict(FACTOR_CFG)
    base_label = asdict(LABEL_CFG)
    base_exec = asdict(EXEC_CFG)
    run_specs = _build_run_specs(args, default_label, default_label_short)
    run_summaries = []

    print("=" * 60)
    print("MHF EVENT-DRIVEN BACKTEST")
    print("=" * 60)
    print(f"Quotes dir: {args.quotes_dir}")
    print(f"Trades dir: {args.trades_dir}")
    print(f"Model type: {args.model_type}")
    print(f"Planned runs: {len(run_specs)}")
    print()

    for idx, spec in enumerate(run_specs, start=1):
        _restore_configs(base_factor, base_label, base_exec)
        _apply_overrides(spec["overrides"])

        print("=" * 60)
        print(f"RUN {idx}/{len(run_specs)}")
        print("=" * 60)
        print(f"Label:      {spec['label']}")
        print(f"LabelShort: {spec['label_short']}")
        print(f"Overrides:  {spec['name']}")
        print(f"Exec gate:  edge>{EXEC_CFG.edge_threshold:.3f}, opp>{EXEC_CFG.opportunity_threshold:.3f}, "
              f"tight>={EXEC_CFG.tight_spread_frac_min:.3f}, vol/spread>={EXEC_CFG.vol_over_spread_min:.3f}")
        print(f"Exec risk:  hold={EXEC_CFG.max_hold_s:.3f}s, tp={EXEC_CFG.tp_ticks:.3f}, "
              f"sl={EXEC_CFG.sl_ticks:.3f}, cooldown={EXEC_CFG.cooldown_s:.3f}s")
        print(f"Label cfg:  horizon={LABEL_CFG.default_horizon_s:.3f}s, tp={LABEL_CFG.tp_ticks:.3f}, "
              f"sl={LABEL_CFG.sl_ticks:.3f}")
        print(f"EMA cfg:    {FACTOR_CFG.ema_fast_ms:.0f}/{FACTOR_CFG.ema_mid_ms:.0f}/{FACTOR_CFG.ema_slow_ms:.0f} ms")

        bt = Backtester(
            quotes_dir=args.quotes_dir,
            trades_dir=args.trades_dir,
            n_files=args.n_files,
            model_type=args.model_type,
        )

        print("─" * 60)
        print("PHASE 1: Generating factor matrix + labels")
        print("─" * 60)
        X, labels, factor_rows, decision_meta = bt.generate_dataset(verbose=True)

        if spec["label"] in labels:
            _, labels_eval, factor_rows_eval, _, _ = Backtester.filter_model_dataset(
                X, labels, factor_rows, decision_meta,
                label_name=spec["label"],
                label_short_name=spec["label_short"],
                tradable_only=True,
            )
            print("\n─" * 60)
            print("FACTOR EVALUATION (individual AUC vs label, tradable subset)")
            print("─" * 60)
            aucs = evaluate_factors_vs_labels(factor_rows_eval, labels_eval, spec["label"])
            sorted_aucs = sorted(aucs.items(), key=lambda x: abs(x[1] - 0.5), reverse=True)
            for fname, auc in sorted_aucs[:20]:
                direction = "+" if auc > 0.5 else "-"
                print(f"  {fname:35s}  AUC={auc:.4f}  {direction}")
        else:
            print(f"Warning: label '{spec['label']}' not found in dataset. "
                  f"Available: {list(labels.keys())[:5]}...")

        if spec["label"] not in labels or spec["label_short"] not in labels:
            print(f"\nCannot train: missing labels. Available: {list(labels.keys())[:10]}")
            continue

        print("\n─" * 60)
        print("PHASE 2: Training dual-head model")
        print("─" * 60)
        bt.train_model(
            X, labels,
            train_frac=args.train_frac,
            label_name=spec["label"],
            label_short_name=spec["label_short"],
            factor_rows=factor_rows,
            decision_meta=decision_meta,
            verbose=True,
        )
        bt.print_validation_diagnostics(
            X, labels, factor_rows,
            decision_meta=decision_meta,
            train_frac=args.train_frac,
            label_name=spec["label"],
            label_short_name=spec["label_short"],
        )

        if args.save_model and len(run_specs) == 1:
            bt.model.save(args.save_model)
            print(f"\nModel saved to {args.save_model}")

        print("\n─" * 60)
        print("PHASE 3: Simulating trades")
        print("─" * 60)
        bt.simulate(verbose=True)

        if args.save_trades and len(run_specs) == 1:
            bt.save_trade_log(args.save_trades)
            print(f"Trade log saved to {args.save_trades}")

        summary = bt.summary_stats()
        summary["run"] = spec["name"]
        run_summaries.append(summary)

    if len(run_summaries) > 1:
        print("\n" + "=" * 60)
        print("GRID SUMMARY")
        print("=" * 60)
        print(f"  {'run':<34} {'trades':>7} {'win_rate':>10} {'total_pnl':>11} "
              f"{'avg_pnl':>9} {'top1%':>8}")
        for row in sorted(run_summaries, key=lambda item: item["total_pnl"], reverse=True):
            print(f"  {row['run'][:34]:<34} {row['trades']:7d} {row['win_rate']:10.2%} "
                  f"{row['total_pnl']:11.1f} {row['avg_pnl']:9.3f} {row['top_1pct_wr']:8.2%}")

    _restore_configs(base_factor, base_label, base_exec)
    print("\nDone.")


if __name__ == "__main__":
    main()
