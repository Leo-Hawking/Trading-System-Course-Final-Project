"""
Global configuration for the MHF trading system.

Copy this file to config.py and fill in your own values before running.
All numerical parameters below are placeholders — real values are omitted.
"""
from dataclasses import dataclass, field
from pathlib import Path
import os

# ─── Alpaca API (set via environment variables) ───
APCA_API_KEY_ID = os.environ["APCA_API_KEY_ID"]
APCA_API_SECRET_KEY = os.environ["APCA_API_SECRET_KEY"]
APCA_BASE_URL = "https://paper-api.alpaca.markets"
APCA_DATA_URL = "https://data.alpaca.markets"
APCA_STREAM_URL = "wss://stream.data.alpaca.markets/v2/iex"

# ─── FIX Protocol ───
APCA_FIX_HOST = os.getenv("APCA_FIX_HOST", "fix-sandbox.alpaca.markets")
APCA_FIX_PORT = int(os.getenv("APCA_FIX_PORT", "9443"))
APCA_FIX_TARGET = "ALPACA"

# ─── Paths ───
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # final_project/
DATA_DIR_QUOTES = PROJECT_ROOT / "ARKKquotes"
DATA_DIR_TRADES = PROJECT_ROOT / "ARKKtrades"
JOURNAL_DIR = PROJECT_ROOT / "strategy" / "mhf_system" / "journals"

# ─── Symbol ───
SYMBOL = "ARKK"
TICK_SIZE = 0.01  # ARKK tick size

# ─── Time Filters (NY) ───
MARKET_OPEN_H, MARKET_OPEN_M = 9, 30
MARKET_CLOSE_H, MARKET_CLOSE_M = 16, 0
EARLY_REGIME_MINUTES = ...   # placeholder
LATE_REGIME_MINUTES = ...    # placeholder


@dataclass
class FactorConfig:
    """EMA half-lives and multi-scale parameters."""
    ema_fast_ms: float = ...   # placeholder
    ema_mid_ms: float = ...    # placeholder
    ema_slow_ms: float = ...   # placeholder
    event_windows: list = field(default_factory=lambda: [...])  # placeholder


@dataclass
class LabelConfig:
    """Executable label parameters."""
    horizons_s: list = field(default_factory=lambda: [...])  # placeholder
    tp_ticks: float = ...          # placeholder
    sl_ticks: float = ...          # placeholder
    default_horizon_s: float = ... # placeholder
    recency_halflife_days: float = ...  # placeholder


@dataclass
class ExecutionConfig:
    """Order execution parameters."""
    tp_ticks: float = ...
    sl_ticks: float = ...
    max_hold_s: float = ...
    cooldown_s: float = ...
    max_position: int = ...
    max_trades_per_min: int = ...
    max_consecutive_loss: int = ...
    equity_fraction: float = ...
    initial_capital: float = ...
    opportunity_threshold: float = ...
    edge_threshold: float = ...
    p_threshold: float = ...
    tight_spread_frac_min: float = ...
    vol_over_spread_min: float = ...
    software_latency_ms: float = ...


@dataclass
class RiskConfig:
    """Risk management parameters."""
    max_position_per_symbol: int = ...
    max_daily_loss_ticks: float = ...
    max_trades_per_minute: int = ...
    max_consecutive_losses: int = ...
    no_trade_open_minutes: int = ...
    no_trade_close_minutes: int = ...
    max_spread_to_trade: float = ...


FACTOR_CFG = FactorConfig()
LABEL_CFG = LabelConfig()
EXEC_CFG = ExecutionConfig()
RISK_CFG = RiskConfig()
