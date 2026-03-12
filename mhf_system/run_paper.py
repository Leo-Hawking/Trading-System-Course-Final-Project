#!/usr/bin/env python3
"""
Run paper trading: connect to Alpaca WebSocket and trade live (paper).

Usage:
    source ~/baseChain/defi/bin/activate
    python -m strategy.mhf_system.run_paper [options]

Options:
    --model PATH     Path to trained model pickle (required for live signals)
    --symbol STR     Symbol to trade (default: ARKK)
    --dry-run        Print signals but don't submit orders
    --edge-threshold FLOAT
    --opportunity-threshold FLOAT
    --tight-spread-frac-min FLOAT
    --vol-over-spread-min FLOAT
    --exec-tp-ticks FLOAT
    --exec-sl-ticks FLOAT
    --max-hold-s FLOAT
    --cooldown-s FLOAT
"""
import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from strategy.mhf_system.paper_trader import PaperTrader
from strategy.mhf_system.config import EXEC_CFG


EXEC_OVERRIDES = {
    "edge_threshold": ("edge_threshold", float),
    "opportunity_threshold": ("opportunity_threshold", float),
    "tight_spread_frac_min": ("tight_spread_frac_min", float),
    "vol_over_spread_min": ("vol_over_spread_min", float),
    "exec_tp_ticks": ("tp_ticks", float),
    "exec_sl_ticks": ("sl_ticks", float),
    "max_hold_s": ("max_hold_s", float),
    "cooldown_s": ("cooldown_s", float),
}


def main():
    parser = argparse.ArgumentParser(description="MHF Paper Trader")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model pickle")
    parser.add_argument("--symbol", type=str, default="ARKK")
    parser.add_argument("--dry-run", action="store_true",
                        help="Don't submit orders, just log signals")
    parser.add_argument("--edge-threshold", type=float, default=None)
    parser.add_argument("--opportunity-threshold", type=float, default=None)
    parser.add_argument("--tight-spread-frac-min", type=float, default=None)
    parser.add_argument("--vol-over-spread-min", type=float, default=None)
    parser.add_argument("--exec-tp-ticks", type=float, default=None)
    parser.add_argument("--exec-sl-ticks", type=float, default=None)
    parser.add_argument("--max-hold-s", type=float, default=None)
    parser.add_argument("--cooldown-s", type=float, default=None)
    args = parser.parse_args()

    for arg_name, (cfg_name, caster) in EXEC_OVERRIDES.items():
        value = getattr(args, arg_name)
        if value is not None:
            setattr(EXEC_CFG, cfg_name, caster(value))

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("paper_trader.log"),
        ],
    )
    logger = logging.getLogger("paper_trader")

    print("=" * 60)
    print("MHF PAPER TRADER")
    print("=" * 60)
    print(f"Symbol:    {args.symbol}")
    print(f"Model:     {args.model or 'None (will not trade)'}")
    print(f"Dry run:   {args.dry_run}")
    print(f"Exec gate: edge>{EXEC_CFG.edge_threshold:.6f}, opp>{EXEC_CFG.opportunity_threshold:.6f}, "
          f"tight>={EXEC_CFG.tight_spread_frac_min:.3f}, vol/spread>={EXEC_CFG.vol_over_spread_min:.3f}")
    print(f"Exec risk: hold={EXEC_CFG.max_hold_s:.3f}s, tp={EXEC_CFG.tp_ticks:.3f}, "
          f"sl={EXEC_CFG.sl_ticks:.3f}, cooldown={EXEC_CFG.cooldown_s:.3f}s")
    print()

    trader = PaperTrader(
        model_path=args.model,
        symbol=args.symbol,
    )

    # Handle graceful shutdown
    def shutdown_handler(signum, frame):
        logger.info("Shutdown signal received...")
        trader.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    try:
        asyncio.run(trader.run())
    except KeyboardInterrupt:
        trader.stop()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        trader.stop()


if __name__ == "__main__":
    main()
