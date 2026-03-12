"""
Data loading, cleaning, and event-stream construction.
Handles both historical parquet files and real-time journal replay.
"""
import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from .config import (
    TICK_SIZE, MARKET_OPEN_H, MARKET_OPEN_M,
    MARKET_CLOSE_H, MARKET_CLOSE_M,
    EARLY_REGIME_MINUTES, LATE_REGIME_MINUTES,
)

# ─────────────────────────────────────────────
#  Loading
# ─────────────────────────────────────────────

def load_parquet_dir(path: str | Path, n_files: Optional[int] = None) -> pl.LazyFrame:
    """Scan all parquet files in *path* into a single LazyFrame."""
    files = sorted(Path(path).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {path}")
    if n_files is not None:
        files = files[:n_files]
    return pl.scan_parquet(
        [str(f) for f in files],
        missing_columns="insert",
        extra_columns="ignore",
    )


# ─────────────────────────────────────────────
#  NY time helpers
# ─────────────────────────────────────────────

def _ny_time():
    return pl.col("t").dt.convert_time_zone("America/New_York").dt.time()


def in_market_hours() -> pl.Expr:
    ny = _ny_time()
    return (ny >= datetime.time(MARKET_OPEN_H, MARKET_OPEN_M)) & (
        ny < datetime.time(MARKET_CLOSE_H, MARKET_CLOSE_M)
    )


def regime_column() -> pl.Expr:
    """Return an expression that tags each row as 'early', 'late', or 'mid'."""
    ny = _ny_time()
    early_end = datetime.time(MARKET_OPEN_H, MARKET_OPEN_M + EARLY_REGIME_MINUTES)
    late_start = datetime.time(MARKET_CLOSE_H - 1, MARKET_CLOSE_M + 60 - LATE_REGIME_MINUTES)
    # Handle late_start properly: 15:50
    late_start = datetime.time(15, 50)
    return (
        pl.when(ny < early_end).then(pl.lit("early"))
        .when(ny >= late_start).then(pl.lit("late"))
        .otherwise(pl.lit("mid"))
        .alias("regime")
    )


# ─────────────────────────────────────────────
#  Quote cleaning
# ─────────────────────────────────────────────

# Trade conditions to exclude (Alpaca-specific)
# "I" = odd lot condition that doesn't update latest/bar
EXCLUDE_TRADE_CONDITIONS = {"I", "W", "Z", "7", "9"}


def clean_quotes(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Clean raw quotes:
    - keep only market hours
    - drop negative/zero spread, crossed quotes, zero-size
    - drop stale quotes (>10% off mid)
    - tag regime
    """
    return (
        lf
        .select(["t", "bp", "ap", "bs", "as"])
        .filter(in_market_hours())
        .with_columns(pl.col("t").dt.date().alias("date"))
        # basic validity
        .filter(
            (pl.col("bp") > 0)
            & (pl.col("ap") > 0)
            & (pl.col("bs") > 0)
            & (pl.col("as") > 0)
        )
        # drop crossed / zero-spread
        .filter(pl.col("ap") > pl.col("bp"))
        # drop stale: price > 10% away from mid
        .with_columns(((pl.col("ap") + pl.col("bp")) / 2).alias("_mid"))
        .filter(
            (((pl.col("bp") - pl.col("_mid")).abs() / pl.col("_mid")) < 0.10)
            & (((pl.col("ap") - pl.col("_mid")).abs() / pl.col("_mid")) < 0.10)
        )
        .drop("_mid")
        .with_columns(regime_column())
        .sort(["date", "t"])
    )


def clean_trades(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Clean raw trades:
    - keep only market hours
    - filter out excluded conditions
    - drop zero-size or zero-price
    """
    has_c = "c" in (lf.collect_schema().names())

    result = (
        lf
        .select(["t", "p", "s"] + (["c"] if has_c else []))
        .filter(in_market_hours())
        .filter((pl.col("p") > 0) & (pl.col("s") > 0))
        .with_columns(pl.col("t").dt.date().alias("date"))
    )

    if has_c:
        # Exclude trades with bad conditions
        # c is a list of strings; exclude if any element is in the bad set
        result = result.filter(
            ~pl.col("c").list.eval(
                pl.element().is_in(list(EXCLUDE_TRADE_CONDITIONS))
            ).list.any()
        )

    return result.sort(["date", "t"])


# ─────────────────────────────────────────────
#  Trade signing (Lee-Ready on L1)
# ─────────────────────────────────────────────

def sign_trades(
    trades_clean: pl.LazyFrame,
    quotes_clean: pl.LazyFrame,
) -> pl.LazyFrame:
    """
    Join trades with quotes (asof backward, 3s tolerance),
    then apply Lee-Ready classification:
      - price >= ask  →  +1 (buy)
      - price <= bid  →  -1 (sell)
      - otherwise     →  sign(price - mid)   (tick rule fallback)
    """
    return (
        trades_clean
        .join_asof(
            quotes_clean.select(["date", "t", "bp", "ap", "bs", "as"]),
            on="t",
            by="date",
            strategy="backward",
            tolerance="3s",
        )
        .drop_nulls(subset=["bp", "ap"])
        .with_columns(((pl.col("ap") + pl.col("bp")) / 2).alias("mid"))
        .with_columns(
            pl.when(pl.col("p") >= pl.col("ap")).then(1)
            .when(pl.col("p") <= pl.col("bp")).then(-1)
            .otherwise(
                pl.when(pl.col("p") > pl.col("mid")).then(1)
                .when(pl.col("p") < pl.col("mid")).then(-1)
                .otherwise(0)
            )
            .alias("sign")
        )
    )


# ─────────────────────────────────────────────
#  Unified event stream
# ─────────────────────────────────────────────

def build_event_stream(
    quotes_clean: pl.LazyFrame,
    trades_signed: pl.LazyFrame,
) -> pl.DataFrame:
    """
    Merge quote and trade events into a single time-ordered stream.
    Each row has:
      - t: timestamp
      - event_type: 'Q' or 'T'
      - quote fields (bp, ap, bs, as_) or NaN
      - trade fields (p, s, sign) or NaN
      - date, regime
    Quote events come before trade events at the same timestamp.
    """
    q_df = (
        quotes_clean
        .with_columns(pl.lit("Q").alias("event_type"))
        .select(["date", "t", "event_type", "bp", "ap", "bs", "as", "regime"])
        .rename({"as": "as_"})
        .with_columns([
            pl.lit(None).cast(pl.Float64).alias("p"),
            pl.lit(None).cast(pl.Int64).alias("s"),
            pl.lit(None).cast(pl.Int32).alias("sign"),
        ])
        .collect()
    )

    t_df = (
        trades_signed
        .with_columns(pl.lit("T").alias("event_type"))
        .with_columns(regime_column())
        .select(["date", "t", "event_type", "bp", "ap", "bs", "as", "regime",
                 "p", "s", "sign"])
        .rename({"as": "as_"})
        .collect()
    )

    events = pl.concat([q_df, t_df], how="diagonal_relaxed")

    # Sort: by time, then Q before T
    events = events.with_columns(
        pl.when(pl.col("event_type") == "Q").then(0).otherwise(1).alias("_sort_key")
    ).sort(["date", "t", "_sort_key"]).drop("_sort_key")

    return events
