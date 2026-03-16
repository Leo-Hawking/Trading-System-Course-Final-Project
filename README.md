> **⚠️ IMPORTANT DISCLAIMER — ACADEMIC PROJECT, NOT PRODUCTION SOFTWARE**
>
> This repository was developed as a **graduate-level course final project** in market microstructure / algorithmic trading. It is **not** a production-ready live trading system and should not be evaluated as one.
>
> ### What this project is intended to demonstrate
>
> - **End-to-end system design:** real-time data ingestion → feature engineering → ML scoring → order execution → risk management
> - **A working Alpaca paper-trading pipeline:** FIX 4.2 order routing with WebSocket-based market data and execution handling
> - **Research infrastructure:** Numba-accelerated offline backtesting and Optuna-based hyperparameter search
> - **Engineering discipline:** event-driven architecture, clear separation of concerns, and a reproducible research workflow
>
> ### Structural limitations
>
> - **Execution / backtest fidelity.**  
>   The backtest is intentionally aligned with the Alpaca paper-trading environment: touch-price execution with effectively infinite liquidity. Market orders incur no commission, and passive orders do not model queue position. This is acceptable for paper-trading validation, but it materially overstates real-world fill quality. A production-grade implementation would require exchange-level execution simulation, including queue dynamics, partial fills, and latency-dependent adverse selection.
>
> - **Market data constraints.**  
>   All data in this project comes from the Alpaca IEX feed (**Level-1 BBO + prints**). Because IEX represents only a small share of consolidated market volume, this introduces stale quotes, less reliable liquidity signals, and sampling bias. As a result, the factor set does not have the data resolution needed for genuine high-frequency edge. A realistic production setting would require richer market data, such as consolidated direct feeds and at least Level-2 depth.
>
> - **Latency constraints.**  
>   End-to-end latency is high relative to true microstructure trading: FIX 4.2 routing runs over the public internet, with REST fallback when needed. At this latency tier, any signal with a sub-second half-life is already materially decayed by the time execution occurs. This project explicitly acknowledges that constraint rather than ignoring it.
>
> - **Risk controls.**  
>   The system includes practical guardrails such as daily loss limits, rate limits, and consecutive-loss halts. However, these controls have not been stress-tested against production-grade failure scenarios such as network partitions, partial-fill pathologies, or exchange halts.
>
> ### How to interpret this repository
>
> This project should be read as a **disciplined prototype** for architecture, research workflow, and execution-aware system design under retail-grade data and infrastructure constraints.
>
> It is **not** evidence of production-ready high-frequency profitability. Converting it into a live-deployable strategy would require:
>
> - realistic fill and queue-position modeling,
> - more complete market data infrastructure (e.g. Level-2 / direct feeds),
> - lower-latency execution infrastructure, and
> - substantial production hardening across all components.
>
> Under the current IEX-level data and internet-latency assumptions, the factor set is not expected to deliver stable live-trading edge. That is an expected consequence of the environment, not a misunderstanding of market microstructure.
>
> ### Configuration
>
> `config.py`, which contains tunable parameters and API credentials, is excluded from this repository via `.gitignore`. A redacted `config.example.py` is included to illustrate the expected configuration structure.
---

# MHF Algorithmic Trading System

## 1. Introduction

This project implements a **Microstructure High-Frequency (MHF)** algorithmic trading system targeting **ARKK** (ARK Innovation ETF), a high-volatility mid-cap ETF. The system ingests real-time Level-1 quote and trade data from the Alpaca IEX feed, constructs a 53-dimensional microstructure factor vector at sub-second granularity, scores every decision event through a dual-head machine-learning model, and executes directional trades with strict risk controls.

The same codebase supports three modes of operation on a single research stack:

- **Historical backtesting** — offline replay with Numba-accelerated simulation
- **Optuna/TPE hyperparameter search** — joint optimisation of execution, risk, factor, and label parameters
- **Alpaca paper trading** — real-time WebSocket event loop with REST order execution

### Key characteristics

| Attribute | Detail |
|---|---|
| Asset | ARKK (ARK Innovation ETF) — high-volatility mid-cap |
| Data source | Alpaca IEX WebSocket — Level-1 quotes + trades |
| Tick size | $0.01 |
| Holding period | 2–9 seconds (configurable) |
| Model | Dual-head: LightGBM + Denoised Linear (L1-regularised logistic) |
| Execution | FIX 4.2 order routing (push-based fills) with REST fallback via Alpaca paper trading API |
| Language / Stack | Python 3.13, Numba JIT, Polars, LightGBM, Optuna, websockets |

The core idea is **not** to predict mid-price returns. Instead, the system predicts:

- $P(\text{target before stop} \mid \text{long})$
- $P(\text{target before stop} \mid \text{short})$

These two probabilities are combined into:

$$\text{opportunity} = \max(P_{\text{long}},\; P_{\text{short}})$$
$$\text{edge} = \text{logit}(P_{\text{long}}) - \text{logit}(P_{\text{short}})$$

Entry is permitted only when both `opportunity` and `|edge|` simultaneously exceed calibrated thresholds.

> **Why log-odds?** When label positive rates are very low (2–5 %), the two head probabilities are compressed near a low baseline (e.g. 0.035 vs 0.055). The probability difference is only 0.020, but the log-odds difference is 0.47 — a ~24× amplification. This makes the threshold gate and search far more sensitive to directional signals.

---

## 2. Market Data Retrieval

### Real-time stream (paper trading)

The paper trader connects to `wss://stream.data.alpaca.markets/v2/iex` via a persistent WebSocket session. After authentication, it subscribes to both the `quotes` and `trades` channels for the configured symbol. Each message is immediately journaled and routed to `_on_quote` or `_on_trade` handlers, which update the state machine, factor engine, and risk manager incrementally.

### Historical data (backtest)

Historical data is stored as Parquet files organised by type:

- **Quotes**: `ARKKquotes/*.parquet` — columns `t, bp, ap, bs, as` (timestamp, bid price, ask price, bid size, ask size).
- **Trades**: `ARKKtrades/*.parquet` — columns `t, p, s, c` (timestamp, price, size, condition codes).

Loading is handled by `data_loader.load_parquet_dir()`, which lazily scans all Parquet files from a directory into a single Polars LazyFrame. The `--n-files` flag selects the first N files by lexicographic filename order.

### Data cleaning

| Step | Quotes | Trades |
|---|---|---|
| Market hours | Keep 09:30–16:00 ET only | Keep 09:30–16:00 ET only |
| Validity | Drop zero/negative price or size | Drop zero price or size |
| Spread | Drop crossed or zero-spread quotes | — |
| Staleness | Drop quotes > 10 % off mid | — |
| Conditions | — | Exclude odd-lot / dark conditions (`I`, `W`, `Z`, `7`, `9`) |
| Regime | Tag `early` (first 5 min), `late` (last 10 min), `mid` | Via asof join |

### Trade signing (Lee-Ready)

Cleaned trades are joined to the nearest prior quote (backward asof, 3 s tolerance). Each trade is classified:

- `price >= ask` → **+1** (buyer-initiated)
- `price <= bid` → **−1** (seller-initiated)
- Otherwise → `sign(price − mid)` (tick-rule fallback)

### Unified event stream

Quote and trade events are merged into a single time-ordered stream. At the same timestamp, quote events are ordered before trade events to ensure that trade signing and state updates always see the latest BBO.

---

## 3. Data Storage Strategy

| Data type | Format | Location | Retention |
|---|---|---|---|
| Historical quotes | Parquet | `ARKKquotes/` | Permanent (date-partitioned) |
| Historical trades | Parquet | `ARKKtrades/` | Permanent (date-partitioned) |
| Live quote journal | NDJSON | `mhf_system/journals/raw_quotes_YYYYMMDD.ndjson` | Per-day append-only |
| Live trade journal | NDJSON | `mhf_system/journals/raw_trades_YYYYMMDD.ndjson` | Per-day append-only |
| Order journal | NDJSON | `mhf_system/journals/orders_YYYYMMDD.ndjson` | Per-day append-only |
| Trained model | Pickle | `models/` | Versioned by date |
| Backtest results | JSON | `results/backtest_results.json` | Overwritten per run |
| TFA search traces | NDJSON + CSV + Parquet + Pickle | `mhf_system/search_runs/tfa_YYYYMMDD_HHMMSS/` | Per-search run |

The **JournalWriter** flushes every event immediately (`flush()` after each write) so that a crash never loses more than a single event. Historical Parquet files are read via Polars lazy scanning, which pushes predicate filters into the I/O layer for zero-copy performance.

---

## 4. Trading Strategy Development

### 4.1 Event-driven state machine

The system is built around an event-driven state machine rather than fixed-interval bars. Core components (defined in `state_machine.py`):

| Component | Role |
|---|---|
| `QuoteState` | Tracks current BBO, spread, mid, microprice, microprice displacement |
| `QuoteTransition` | Classifies each quote update (bid-up, ask-down, refresh, deplete, etc.) |
| `TradeAccumulator` | Multi-scale EMA of signed trade volume and count (buy vs. sell) |
| `AbsorptionTracker` | Tracks cumulative bid/ask depletion and exhaustion ratios |
| `MotifTracker` | Circular-buffer bigram counter for microstructure motif patterns |
| `DecisionDetector` | Fires a decision event on meaningful state changes (200 ms cooldown) |

The backtest hot path uses Numba-compiled numerical kernels (`numba_engine.py`) for performance; the paper/live path uses the Python object model for simpler incremental operation.

### 4.2 Factor engine (53 dimensions)

At every decision event, the `FactorEngine` reads all state machine accumulators and emits a 53-element feature vector. Factors are grouped into six categories plus interaction cross-terms (see **Appendix A** for the full table).

All factors are:
- **Spread-normalised**: raw values divided by `max(spread, tick_size)` to ensure scale invariance.
- **Multi-scale**: key signals are tracked at three EMA half-lives (fast, mid, slow) to capture both momentum and regime.
- **Irregularly-sampled**: EMA uses exact exponential decay (`exp(−dt / halflife)`) at each event, not fixed-interval approximation.
- **Stateless across days**: accumulators are reset at the start of each trading day.
- **Clipped before model input**: all features are clipped to `[−10, 10]` and `NaN`/`Inf` are replaced with 0.

### 4.3 Labelling

Labels are constructed from future **bid/ask paths** (not mid-return), making them directly executable:

- **Y_long** = 1 if, starting from the execution point, the bid reaches `entry + tp_ticks × tick_size` before the ask reaches `entry − sl_ticks × tick_size` within the horizon.
- **Y_short** = 1 if the ask reaches `entry − tp_ticks × tick_size` before the bid reaches `entry + sl_ticks × tick_size` within the horizon.

A configurable software-latency offset (default 200 ms) is applied: the execution point is the first **quote event** at or after `t_signal + latency`. Trade events are excluded from the execution-point search to avoid stale forward-filled prices.

Labels are computed via Numba-accelerated kernels. Multiple horizons (1 s, 2 s, 3 s, 4.5 s, 5 s) are supported, each producing `Y_long`, `Y_short`, `Y_tbs_long`, `Y_tbs_short`, `Y_first_touch`, and MFE/MAE.

### 4.4 Dual-head model

The model consists of two independent classification heads:

| Head | Target | Algorithm |
|---|---|---|
| **P_long** | Y_long (probability of target-before-stop, long direction) | LightGBM (GBDT, 500 rounds, early stopping) |
| **P_short** | Y_short (probability of target-before-stop, short direction) | LightGBM (same architecture) |

Supported model types:

| Type | Description |
|---|---|
| `offline_lgbm` | Default. Full-sample LightGBM with validation early stopping. When validation positive rate < 10 % (sparse labels), early stopping is automatically disabled to prevent premature termination. |
| `denoised_linear` | L1-regularised logistic regression with standard scaling. Can export linear parameters for the Numba fast path. |
| `logistic` | Batch logistic baseline for comparison. |
| `auto` | Currently equivalent to `offline_lgbm`. |

Training defaults: `learning_rate=0.03`, `num_boost_round=500`, `early_stopping_rounds=300`, `num_leaves=31`, `max_depth=6`, `feature_fraction=0.85`, `bagging_fraction=0.8`, `lambda_l2=1.0`.

Training uses only the **tradeable decision subset** (decisions that pass current execution rules), reducing train/test distribution mismatch.

### 4.5 Entry signal

From the two head predictions:

$$\text{opportunity} = \max(P_{\text{long}},\; P_{\text{short}})$$
$$\text{edge} = \text{logit}(P_{\text{long}}) - \text{logit}(P_{\text{short}})$$

Entry requires **all** of the following conditions simultaneously:

1. `opportunity > opportunity_threshold`
2. `|edge| > edge_threshold`
3. `tight_spread_frac >= tight_spread_frac_min`
4. `vol_over_spread >= vol_over_spread_min`
5. `spread ≤ max_spread_to_trade` (risk gate)
6. Regime is not `early` or `late` blackout
7. No existing position (single-position constraint)
8. Cooldown elapsed since last close
9. Daily loss limit not breached

Direction is determined by the sign of `edge`: positive → long, negative → short.

### 4.6 Exit logic

Positions are monitored on every quote update:

| Exit condition | Trigger |
|---|---|
| **Take-profit** | Bid ≥ TP price (long) or Ask ≤ TP price (short) |
| **Stop-loss** | Bid ≤ SL price (long) or Ask ≥ SL price (short) |
| **Timeout** | Hold duration exceeds `max_hold_s` |
| **Signal reversal** | Model flips to opposite direction while in position |
| **Spread widened** | BBO spread exceeds threshold during hold |
| **EOD flatten** | Forced close at 15:50 ET daily |

The SL constraint ensures `sl_ticks ≤ tp_ticks`, giving a reward-to-risk ratio ≥ 1.0. No overnight positions are held.

---

## 5. Code Explanation

### Directory structure

```text
final_project/
├── ARKKquotes/                        Historical quote parquet files
├── ARKKtrades/                        Historical trade parquet files
└── strategy/
    └── mhf_system/
        ├── __init__.py
        ├── config.py                  Global parameters, paths, API keys, all config dataclasses
        ├── data_loader.py             Polars data loading, cleaning, signing, event stream construction
        ├── state_machine.py           Python incremental state machine definitions (live path)
        ├── factors.py                 53 factor definitions + FactorEngine class
        ├── labels.py                  Numba-accelerated executable labels
        ├── model.py                   Offline LightGBM / L1 linear / logistic model layer
        ├── numba_engine.py            Backtest hot-path Numba kernels
        ├── risk.py                    Risk management and exit rules
        ├── backtest.py                Three-phase backtest engine
        ├── fix_client.py              Async FIX 4.2 client for low-latency order routing
        ├── paper_trader.py            Alpaca Paper Trading WebSocket loop
        ├── run_backtest.py            Backtest CLI entry point
        ├── run_paper.py               Paper Trading CLI entry point
        ├── run_tfa_search.py          Optuna/TPE search entry point
        ├── test_labels.py             Label consistency tests
        └── journals/                  Paper Trading raw event and order logs
```

### Module map

| Module | Purpose |
|---|---|
| `config.py` | Global constants: API credentials (env-var override), paths, symbol, tick size, and all dataclass configs (`FactorConfig`, `LabelConfig`, `ExecutionConfig`, `RiskConfig`) |
| `data_loader.py` | Parquet loading, quote/trade cleaning, Lee-Ready trade signing, unified event stream construction |
| `state_machine.py` | `QuoteState`, `QuoteTransition`, `TradeAccumulator`, `AbsorptionTracker`, `MotifTracker`, `DecisionDetector`, `EMAAccumulator`, `MultiScaleEMA` |
| `factors.py` | `FactorEngine` — computes all 53 factors from state machine state at each decision event |
| `labels.py` | Numba-accelerated executable label construction from future bid/ask paths |
| `model.py` | `DualHeadModel` with `OfflineLGBMHead` and `DenoisedLinearHead`; `compute_edge()` for log-odds scoring; `prepare_features()` for clipping/NaN handling |
| `numba_engine.py` | Numba JIT-compiled backtest kernels: `_fill_factor_row` (53 factors), `compute_factor_matrix_for_day`, `simulate_linear_day` |
| `risk.py` | `RiskManager` with `Position` tracking, `can_open()` gate checks, `should_flatten()` exit conditions, daily PnL and rate tracking |
| `backtest.py` | `Backtester` — 3-phase pipeline: (1) generate dataset, (2) train model, (3) simulate with Numba engine |
| `fix_client.py` | `AlpacaFIXClient` — async FIX 4.2 client: SSL connection, Logon/Logout/Heartbeat, NewOrderSingle with push-based ExecutionReport fill tracking, OrderCancelRequest |
| `paper_trader.py` | `PaperTrader` — real-time WebSocket event loop, FIX order routing (REST fallback), `AlpacaREST` position queries, `JournalWriter`, reconciliation |
| `run_tfa_search.py` | Optuna TPE hyperparameter search with `CachedBacktester` and `TrialCache` for multi-level caching |
| `run_backtest.py` | CLI entry point for backtesting |
| `run_paper.py` | CLI entry point for paper trading with config overrides |

### Data flow

```text
Alpaca WebSocket / Parquet files
        │
        ▼
  data_loader.py  ──►  clean_quotes + clean_trades + sign_trades
        │
        ▼
  state_machine.py  ──►  QuoteState, Transitions, TradeAccumulator, Motifs
        │
        ▼
  DecisionDetector  ──►  fires decision events (200 ms cooldown)
        │
        ▼
  factors.py  ──►  53-dimensional factor vector
        │
        ▼
  model.py  ──►  P_long, P_short → opportunity, edge
        │
        ▼
  risk.py  ──►  entry gates → position open → exit monitoring
        │
        ▼
  paper_trader.py / numba_engine.py  ──►  order execution / PnL
```

---

## 6. Testing and Optimisation

### Backtesting

The `Backtester` implements a rigorous 3-phase protocol:

1. **Phase 1 — Dataset generation** (`generate_dataset()`): Replay all historical events through the state machine. At each decision event, record the 53-factor vector and compute executable labels from future bid/ask paths.
2. **Phase 2 — Model training** (`train_model()`): Split by decision-row order (not by whole days). Filter to the tradeable decision subset under current execution rules, then train dual-head long/short models.
3. **Phase 3 — Simulation** (`simulate()`): Re-run the event stream through the Numba-compiled `simulate_linear_day` kernel (for linear models) or Python simulation (for tree models), executing the full state machine → factor → scoring → position management loop.

### Hyperparameter search (TFA)

`run_tfa_search.py` uses **Optuna's Tree-structured Parzen Estimator (TPE)** to jointly optimise execution, risk, factor, and label parameters. The search leverages a **TrialCache** with three cache levels:

- **Level 0**: Day-level numpy arrays (loaded once from Polars, never recomputed)
- **Level 1**: State machine output, keyed by factor parameters (reused when only label/execution params change)
- **Level 2**: Full dataset (X, labels), keyed by factor + label parameters

Key design choices:
- Each trial scores only on the **validation segment** trade results, not full-sample replay
- Label parameters and execution parameters use the **same** `tp/sl/horizon` to eliminate train-test mismatch
- The search space constrains payoff structure to prevent `tp << sl` trials from dominating
- Every trial's parameters and metrics are persisted to disk

Each search run saves to `strategy/mhf_system/search_runs/tfa_YYYYMMDD_HHMMSS/`:
- `metadata.json`, `trials.ndjson`, `trials.csv`, `trials.parquet`, `best_trial.json`, `summary.json`, `study.pkl`

### Label construction

Labels are computed via Numba JIT kernels that scan forward from each decision event's execution point. The first-touch methodology determines which barrier (TP or SL) is reached first within the configured horizon.

---

## 7. Automation and Scheduling

### Environment setup

```bash
cd "/Users/leoliu/Documents/realtime/final_project/strategy"
source ~/baseChain/defi/bin/activate
```

Dependencies: `polars`, `numpy`, `numba`, `scikit-learn`, `lightgbm`, `optuna`, `websockets`, `requests`, `scipy`.

### Backtest

```bash
python -m mhf_system.run_backtest \
  --n-files 14 \
  --model-type offline_lgbm \
  --save-model model.pkl \
  --save-trades trades.parquet
```

`--save-trades` writes Parquet if the suffix is `.parquet`, CSV otherwise.

### Hyperparameter search

```bash
python -m mhf_system.run_tfa_search \
  --n-files 5 \
  --n-trials 50 \
  --model-type offline_lgbm \
  --results-dir mhf_system/search_runs
```

### Paper trading

```bash
# Dry-run to observe signals without submitting orders
python -m mhf_system.run_paper \
  --model model.pkl \
  --symbol ARKK \
  --edge-threshold 1.36 \
  --opportunity-threshold 0.82 \
  --dry-run

# Live paper trading
python -m mhf_system.run_paper \
  --model model.pkl \
  --symbol ARKK 
```

The paper trader automatically reconnects on WebSocket disconnection and handles SIGINT/SIGTERM for graceful shutdown (cancels open orders, closes positions).

### Recommended research-to-deployment workflow

```bash
# 1. Hyperparameter search
python -m strategy.mhf_system.run_tfa_search \
  --n-files 5 --n-trials 50 --model-type offline_lgbm

# 2. Formal backtest with best-trial absolute thresholds
python -m strategy.mhf_system.run_backtest \
  --n-files 5 --model-type offline_lgbm \
  --edge-threshold 1.20 --opportunity-threshold 0.80 \
  --save-model model.pkl \
  --save-trades strategy/mhf_system/backtests/ARKK_20260308.parquet

# 3. Dry-run observation
python -m strategy.mhf_system.run_paper \
  --model model.pkl \
  --symbol ARKK --edge-threshold 1.20 --opportunity-threshold 0.80 --dry-run

# 4. Live paper trading
python -m strategy.mhf_system.run_paper \
  --model model.pkl \
  --symbol ARKK --edge-threshold 1.20 --opportunity-threshold 0.80
```

Use date-versioned model filenames. Do not overwrite a model file while a paper trader process is running.

---

## 8. Paper Trading and Monitoring

### Architecture

The `PaperTrader` class manages the full lifecycle:

1. **WebSocket loop** (`_ws_loop`): Persistent async connection with automatic reconnection. Each message is immediately journaled and routed to the appropriate handler.
2. **State update** (`_on_quote`, `_on_trade`): Updates `QuoteState`, `QuoteTransition`, `TradeAccumulator`, `AbsorptionTracker`, `MotifTracker`, and `FactorEngine` — identically to the backtest path.
3. **Decision evaluation** (`_check_decision`): On each decision event, computes the 53-factor vector, scores with the dual-head model, evaluates all entry conditions.
4. **Order execution** (`_enter`, `_flatten`): Submits aggressive IOC limit orders (ask + 1 tick for buys, bid − 1 tick for sells) via **FIX 4.2** protocol. Fills are confirmed through push-based ExecutionReports (no polling required). If FIX is disconnected, falls back to REST submission with poll-based fill confirmation.
5. **Position management** (`_check_exit`): On every quote event, evaluates TP/SL/timeout/reversal/spread-widened exit conditions.
6. **Reconciliation**: Every 10 seconds, queries Alpaca REST API to verify local position state matches broker state. All quantities from Alpaca are normalised via `abs()` (Alpaca returns signed qty for short positions). Detects and fixes: Alpaca flat but local has position → force clear; Alpaca has position but local is flat → close orphan; direction/quantity mismatch → sync to Alpaca.
7. **Heartbeat logging**: Every 30 seconds, logs diagnostic counters (quotes, trades, decisions, signals, filtered, BBO, position status).

### Position sizing

Dynamic equity-based sizing: `qty = floor(equity_fraction × account_equity / reference_price)`. Equity is queried from Alpaca in real-time before each entry.

### Execution differences from backtest

| Aspect | Backtest | Paper Trading |
|---|---|---|
| Order protocol | N/A (simulated) | **FIX 4.2** (push-based ExecutionReport fills); REST fallback if FIX disconnected |
| Fill assumption | Instantaneous, 100 % fill | IOC limit → FIX ExecutionReport confirmation (sub-second) |
| Partial fills | Not simulated | Handled: entry uses actual filled qty; exit retries with widening limit |
| HTTP errors | N/A | 403 (Forbidden) and 429 (Rate Limited) explicitly caught and logged |
| Post-close verification | N/A | `GET /v2/positions/{symbol}` confirms flat; internal state only cleared on confirmation |
| Reconciliation | N/A | 10-second periodic position sync with Alpaca (signed-qty normalised) |

### Risk controls (live)

| Control | Value |
|---|---|
| Max 1 open position at a time | Enforced by `RiskManager.can_open()` |
| Max spread to trade | 1.5 ticks (from `RISK_CFG.max_spread_to_trade`) |
| Early regime blackout | First 5 minutes after open |
| Late regime blackout | Last 10 minutes before close |
| Max trades per minute | 30 |
| Max daily loss | 10,000 ticks |
| Cooldown between trades | Configurable (default 1.5 s) |
| EOD flatten | 15:50 ET |
| Exit retry | Up to 3 IOC attempts with widening limit; fallback to `DELETE /v2/positions/{symbol}` |

### Journals

All raw data is written to `journals/*.ndjson`:
- `raw_quotes_YYYYMMDD.ndjson` — raw quote stream
- `raw_trades_YYYYMMDD.ndjson` — raw trade stream
- `orders_YYYYMMDD.ndjson` — order submissions and fills

---

## 9. Results and Lessons Learned

### Backtest performance

Backtest results are stored in `results/backtest_results.json`. Key metrics include:
- **Sharpe ratio** (annualised, tick-based PnL)
- **Win rate** and average win/loss in ticks
- **Max drawdown**
- **Trade count** and exit reason distribution (TP / SL / timeout / reversal)

### Evaluation philosophy

The system abandons traditional Rank-IC / mid-return evaluation in favour of executable metrics:
- **Classification**: AUC, LogLoss, Brier Score
- **Executable expectancy**: P(target before stop) by score bucket, E[MFE] / E[MAE] by bucket
- **Horizon decay**: performance across 1 s / 2 s / 3 s / 5 s horizons
- **Regime stability**: tight vs. wide spread, open / mid / close time buckets

### Lessons learned

1. **Spread normalisation is essential**: Without normalising factors by spread, model performance degrades on days with wider-than-usual spreads.
2. **Multi-scale EMA captures both momentum and regime**: A single EMA half-life misses either fast signals or slow regime shifts. Three scales (fast ~300 ms, mid ~1300 ms, slow ~4750 ms) provide complementary information.
3. **Interaction features boost non-linear capture**: 8 cross-term features (e.g., `mp_persist_fast × realized_vol_30s`) improved the LightGBM model's ability to capture regime-dependent signal strength.
4. **SL ≤ TP constraint improves survival**: Constraining stop-loss ≤ take-profit creates a reward-to-risk ratio ≥ 1.0.
5. **Executable labels outperform mid-return labels**: Labelling based on actual bid/ask paths eliminates bid-ask bounce and produces more accurate probability estimates.
6. **Numba JIT is critical for iteration speed**: The Numba-compiled backtest kernel runs 50–100× faster than the equivalent Python loop, enabling hundreds of Optuna trials per search.
7. **Sparse labels require special handling**: When positive rates are < 10 %, LightGBM early stopping can terminate at round 1. The system auto-disables early stopping in this regime.
8. **IEX data covers ~2.5 % of market volume**: All factors and execution logic are designed around this constraint: the system does not rely on full-book depth or queue position.
9. **Alpaca returns signed qty for short positions**: The Alpaca REST API returns negative `qty` values for short positions (e.g. `-753` instead of `753`). Failing to normalise with `abs()` causes false-positive reconciliation mismatches, internal state corruption, and orphan positions. All broker-reported quantities must be sign-normalised before comparison.
10. **FIX push-based fills eliminate polling windows**: REST-based fill confirmation required 5 × 200 ms polling, during which internal state could drift. FIX ExecutionReports are pushed immediately, closing the state-sync gap.

### Troubleshooting order

1. **Label configuration first**: check `tp_ticks`, `sl_ticks`, `horizon_s`
2. **Execution gates second**: check `edge_threshold`, `opportunity_threshold`, `tight_spread_frac_min`
3. **Position management third**: check `tp_ticks`, `sl_ticks`, `max_hold_s`, `cooldown_s`
4. **Factor time scales last**: check `ema_fast_ms`, `ema_mid_ms`, `ema_slow_ms`

If search produces all-negative PnL, check whether the model predictions are compressed into a very narrow range (e.g. `[0.03, 0.06]`), which indicates premature early stopping or excessive regularisation.

---
## 10. Generalization, Data Coverage, and the Execution Bottleneck (Current Limitations)

While the MHF system demonstrates a robust end-to-end architecture, the current backtest results also expose the practical limits of extracting short-horizon alpha under severe data and infrastructure constraints.

* **Training vs. Out-of-Sample Reality:** In-sample results suggest that the dual-head model, combined with strict TP/SL logic and event-driven execution control, can identify statistically meaningful patterns. However, this edge degrades materially out of sample, especially once realistic execution frictions are imposed. This gap should not be interpreted simply as a failure of the system design; rather, it reflects how fragile microstructure alpha becomes when even modest latency and incomplete market visibility are introduced.

* **A Structural Limitation of the Data:** The system is built on Alpaca's standard data access, which provides only Level-1 quotes and trade prints from IEX. In practice, this represents only a small fraction of consolidated U.S. equity market activity, and excludes the richer Level-2 and Level-3 order-book information that many short-horizon signals implicitly rely on. As a result, the model is forced to infer microstructure dynamics from a highly incomplete view of the market. This severely limits both the quality and persistence of the extracted signals.

* **Short Factor Half-Life and Alpha Decay:** The current factor set is designed for very short intraday horizons, where signal half-life is measured in hundreds of milliseconds to a few seconds. In such a setting, any informational edge decays extremely quickly. Without full-depth data and queue-level visibility, the strategy is effectively competing on stale or partial information, which sharply reduces the tradable value of the signals by the time they are acted upon.

* **Latency as a First-Order Constraint:** The implementation is written in Python and operates over a public retail API stack rather than colocated institutional infrastructure. To reflect this disadvantage, the backtest manually introduces a 200 ms software latency (`software_latency_ms`). At the horizons targeted by this strategy, 200 ms is economically meaningful: it can erase a large portion of the expected edge before execution even begins. In other words, the issue is not only whether a signal exists, but whether it survives long enough to be monetized under realistic retail conditions.

* **The Spread and Adverse Selection Problem:** In a highly centralized, competitive, and informationally efficient market such as U.S. equities, crossing the spread aggressively as a taker imposes a substantial hurdle. Even when the model detects a directional tendency, the remaining alpha is often too small to reliably overcome bid-ask spread costs, adverse selection, and quote instability. This is especially true when competing against institutional participants that possess both superior market data and lower-latency execution infrastructure.

* **Why Stable Weekly Profitability Is Extremely Hard:** The goal of earning stable profits within one week in this environment is inherently ambitious. The strategy is attempting to harvest fleeting intraday alpha from one of the most efficient financial markets in the world, while operating with incomplete data, no depth-of-book visibility, no queue priority, and materially slower execution. Under these conditions, the difficulty of generating consistent net alpha is not surprising. This should be understood primarily as a market-structure and infrastructure challenge, rather than evidence that the underlying strategy framework is conceptually unsound.

* **The Illusion of Paper Trading:** It is also important to recognize that paper trading provides execution assumptions that are often unrealistically favorable, such as simplified fills and the absence of true order-book competition. If a strategy still struggles under these benign assumptions, the constraint is unlikely to be just implementation noise. At the same time, weak paper-trading profitability does not necessarily invalidate the architecture itself, because the architecture was tested under a severe information and latency handicap from the outset.

* **Conclusion:** The present limitation is best characterized as an execution-and-information bottleneck, not a structural failure of the strategy design. The event-driven framework, factor engine, executable labels, and probabilistic gating logic remain coherent and technically sound. What is currently missing is a sufficiently strong and persistent alpha source that can survive real-world spread costs and latency under limited Level-1 retail data. Future improvement should therefore focus on either (1) acquiring richer market data and lower-latency infrastructure, or (2) shifting the strategy toward slightly longer intraday horizons where signal decay is slower and execution frictions are less dominant.

## 11. Compliance and Legal

- This system operates exclusively in **Alpaca's paper trading environment** (`paper-api.alpaca.markets`). No real capital is deployed, and no live orders are sent to the market.
- All API credentials used in the system are paper-trading keys loaded from environment variables (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`).
- The project is developed strictly for **educational and research purposes** as a final course project.
- Market data is accessed through Alpaca's API and is subject to Alpaca's licensing and redistribution terms.
- No proprietary exchange data, paid market-data feed, or redistributed licensed order-book data is included in this project.
- Paper-trading fills are simulated by Alpaca and do not constitute a true exchange-level replay of historical market microstructure or queue dynamics.

---

## 12. Conclusion

The MHF system successfully demonstrates a robust, end-to-end engineering framework for microstructure-aware, event-driven algorithmic trading. Although the current results also highlight the extreme difficulty of extracting net-profitable short-horizon alpha from incomplete Level-1 retail data, this should not be confused with a failure of the system's architecture. On the contrary, the project shows that the underlying structure is coherent, extensible, and technically well aligned with modern quantitative trading workflows.

The core design choices — an event-driven state machine, spread-normalized multi-scale factors, executable label construction, a dual-head probability model, and edge-based entry gating — together form a logically consistent pipeline from raw market data to automated order generation. Backtesting and paper trading share the same state machine, factor engine, model interface, and risk manager, with execution-specific differences isolated to the paper-trading REST layer. This separation of concerns makes the system practical for research iteration while preserving consistency between offline and online components.

At the same time, the project makes an important empirical point: in highly efficient U.S. equity markets, short-horizon alpha is extremely difficult to monetize without richer data, faster infrastructure, and stronger information advantages. With only partial Level-1 visibility, no Level-2/Level-3 depth, and a realistic 200 ms latency handicap, even a structurally sound strategy may fail to convert statistical signal into stable net profitability. This outcome is itself a valuable finding, because it clarifies where the true bottleneck lies: not primarily in system design, but in the gap between retail-grade inputs and institutional-grade market competition.

The Numba-accelerated backtest and Optuna-driven parameter search provide an efficient experimental loop for validating and invalidating hypotheses. As a final_project, the system therefore succeeds on two levels: it delivers a functioning quantitative trading architecture, and it offers a realistic diagnosis of the practical barriers to short-term alpha generation in live-like market conditions.

**Best practices for coordinating backtest and paper trading:**

- The backtest is responsible for research and model production; the paper trader only loads a fixed model and executes it.
- Never overwrite a model file while a paper trader is running.
- Use date-versioned model filenames.
- Always dry-run for at least one session before enabling live paper orders.
- Keep backtest outputs, TFA outputs, and paper logs in separate directories.

---

## Appendix A: Factor Table

| # | Name | Group | Description | Computation |
|---|---|---|---|---|
| 1 | `mp_persist_fast` | Persistence / Pressure | Fast-scale microprice persistence | EMA(microprice displacement, half-life=fast) |
| 2 | `mp_persist_mid` | Persistence / Pressure | Mid-scale microprice persistence | EMA(microprice displacement, half-life=mid) |
| 3 | `mp_persist_slow` | Persistence / Pressure | Slow-scale microprice persistence | EMA(microprice displacement, half-life=slow) |
| 4 | `mp_accel` | Persistence / Pressure | Microprice acceleration | fast − mid |
| 5 | `mp_confirm` | Persistence / Pressure | Microprice trend confirmation | 1.0 if fast, mid, slow all same sign; else 0 |
| 6 | `qtilt_fast` | Persistence / Pressure | Fast-scale queue tilt (log bid/ask size ratio) | EMA(log((bid_sz+1)/(ask_sz+1)), fast), at 1-tick spread only |
| 7 | `qtilt_mid` | Persistence / Pressure | Mid-scale queue tilt | EMA(queue tilt, mid) |
| 8 | `qtilt_slow` | Persistence / Pressure | Slow-scale queue tilt | EMA(queue tilt, slow) |
| 9 | `qtilt_accel` | Persistence / Pressure | Queue tilt acceleration | fast − mid |
| 10 | `qtilt_confirm` | Persistence / Pressure | Queue tilt trend confirmation | 1.0 if all three scales same sign; else 0 |
| 11 | `signed_qs_fast` | Persistence / Pressure | Fast-scale signed quote state | EMA(impulse score, fast) / spread_ticks |
| 12 | `signed_qs_mid` | Persistence / Pressure | Mid-scale signed quote state | EMA(impulse score, mid) / spread_ticks |
| 13 | `signed_qs_slow` | Persistence / Pressure | Slow-scale signed quote state | EMA(impulse score, slow) / spread_ticks |
| 14 | `ask_depletion` | Absorption / Depletion | Cumulative ask-side depletion | Tracked by AbsorptionTracker |
| 15 | `bid_depletion` | Absorption / Depletion | Cumulative bid-side depletion | Tracked by AbsorptionTracker |
| 16 | `refresh_imb_fast` | Absorption / Depletion | Fast-scale refresh imbalance (bid − ask) | EMA(bid_refresh_sz, fast) − EMA(ask_refresh_sz, fast) |
| 17 | `refresh_imb_mid` | Absorption / Depletion | Mid-scale refresh imbalance | EMA(bid_refresh, mid) − EMA(ask_refresh, mid) |
| 18 | `refresh_imb_slow` | Absorption / Depletion | Slow-scale refresh imbalance | EMA(bid_refresh, slow) − EMA(ask_refresh, slow) |
| 19 | `exh_buy` | Absorption / Depletion | Ask-side exhaustion ratio | AbsorptionTracker.ask_exhaustion_ratio() |
| 20 | `exh_sell` | Absorption / Depletion | Bid-side exhaustion ratio | AbsorptionTracker.bid_exhaustion_ratio() |
| 21 | `flow_imb_fast` | Event Intensity | Fast-scale signed flow imbalance | (buy_vol − sell_vol) / (buy_vol + sell_vol + ε) at fast scale |
| 22 | `flow_imb_mid` | Event Intensity | Mid-scale signed flow imbalance | Same formula at mid scale |
| 23 | `flow_imb_slow` | Event Intensity | Slow-scale signed flow imbalance | Same formula at slow scale |
| 24 | `count_imb_fast` | Event Intensity | Fast-scale trade count imbalance | (buy_count − sell_count) / (buy_count + sell_count + ε) at fast |
| 25 | `count_imb_mid` | Event Intensity | Mid-scale trade count imbalance | Same formula at mid scale |
| 26 | `count_imb_slow` | Event Intensity | Slow-scale trade count imbalance | Same formula at slow scale |
| 27 | `qrev_up_fast` | Event Intensity | Quote revision intensity (upward) | EMA impulse count of bid-up or ask-up events |
| 28 | `qrev_down_fast` | Event Intensity | Quote revision intensity (downward) | EMA impulse count of bid-down or ask-down events |
| 29 | `qrev_spread_widen_fast` | Event Intensity | Spread widening intensity | EMA impulse count of spread widen events |
| 30 | `qrev_spread_tighten_fast` | Event Intensity | Spread tightening intensity | EMA impulse count of spread tighten events |
| 31 | `tq_ratio_fast` | Event Intensity | Trade-to-quote ratio | (buy_count + sell_count) / quote_intensity at fast scale |
| 32 | `gap_trade_surprise` | Event Intensity | Trade inter-arrival surprise | (current_gap − EMA_gap) / std_gap for trades |
| 33 | `gap_quote_surprise` | Event Intensity | Quote inter-arrival surprise | (current_gap − EMA_gap) / std_gap for quotes |
| 34 | `motif_buy_ft` | Motif Pattern | Buy follow-through motif score | Bigram count of buy→ask_up patterns / spread_ticks |
| 35 | `motif_buy_fail` | Motif Pattern | Buy failure motif score | Bigram count of buy→ask_down patterns / spread_ticks |
| 36 | `motif_net_buy` | Motif Pattern | Net buy motif score | Aggregated buy-side motif score / spread_ticks |
| 37 | `motif_net_sell` | Motif Pattern | Net sell motif score | Aggregated sell-side motif score / spread_ticks |
| 38 | `tight_spread_frac` | Resiliency / Regime | Fraction of time at minimum spread | EMA(is_tight) / EMA(total_quotes) over 3 s window |
| 39 | `vol_over_spread` | Resiliency / Regime | Realised volatility relative to spread | sqrt(EMA(Δmid², 2 s)) / max(spread, tick) |
| 40 | `buy_fail_rate` | Resiliency / Regime | Buy burst failure rate | EMA(failures) / EMA(bursts) over 5 s |
| 41 | `time_since_price_move_ms` | Resiliency / Regime | Milliseconds since last price-level change | ts_now − ts_last_price_move |
| 42 | `intraday_frac` | Regime Context | Intraday clock (0 at open, 1 at close) | (ts − day_start) / 6.5 h |
| 43 | `session_drift_ticks` | Regime Context | Cumulative session drift from open | (mid − open_mid) / tick_size |
| 44 | `realized_vol_30s` | Regime Context | 30-second realised volatility in ticks | sqrt(EMA(Δmid², 30 s)) / tick_size |
| 45 | `spread_ema_ratio` | Regime Context | Current spread vs. 30 s average | spread / EMA(spread, 30 s) |
| 46 | `ix_mp_x_vol` | Interaction (Regime × Signal) | Microprice × Volatility | mp_persist_fast × realized_vol_30s |
| 47 | `ix_mp_x_intraday` | Interaction (Regime × Signal) | Microprice × Time-of-day | mp_persist_fast × intraday_frac |
| 48 | `ix_flow_x_spread` | Interaction (Regime × Signal) | Flow × Spread regime | flow_imb_fast × spread_ema_ratio |
| 49 | `ix_qtilt_x_drift` | Interaction (Regime × Signal) | Queue tilt × Session drift | qtilt_fast × session_drift_ticks |
| 50 | `ix_mp_x_flow` | Interaction (Signal × Signal) | Microprice × Flow | mp_persist_fast × flow_imb_fast |
| 51 | `ix_depletion_imb` | Interaction (Signal × Signal) | Depletion imbalance | ask_depletion − bid_depletion |
| 52 | `ix_mp_x_tight` | Interaction (Signal × Signal) | Microprice × Spread tightness | mp_persist_fast × tight_spread_frac |
| 53 | `ix_flow_x_vol` | Interaction (Signal × Signal) | Flow × Volatility | flow_imb_fast × realized_vol_30s |

---

## Appendix B: Hyperparameter Table

### Execution / Label Parameters (searched by Optuna)

| Name | Search Range | Step | Description |
|---|---|---|---|
| `tp_ticks` | {4.0, 5.0, 6.0, 7.0} | categorical | Take-profit distance in ticks |
| `sl_ticks` | [2.5, tp_ticks] | 0.5 | Stop-loss distance in ticks (constrained ≤ TP) |
| `edge_threshold` | [1.0, 1.5] | 0.01 | Minimum absolute edge (log-odds) for entry |
| `opportunity_threshold` | [0.6, 0.95] | 0.01 | Minimum max(P_long, P_short) for entry |
| `tight_spread_frac_min` | [0.40, 0.60] | 0.05 | Minimum fraction of time at tight spread |
| `horizon_s` | {2.0, 2.5, 3.0, 3.5, 4.0} | categorical | Label and max-hold horizon in seconds |
| `cooldown_s` | [1.0, 2.5] | 0.5 | Minimum seconds between consecutive trades |

### Factor Parameters (searched by Optuna)

| Name | Search Range | Step | Description |
|---|---|---|---|
| `ema_fast_ms` | [100, 400] | 50 | Fast EMA half-life in milliseconds |
| `ema_mid_ms` | [700, 1600] | 100 | Mid EMA half-life in milliseconds |
| `ema_slow_ms` | [3000, 5000] | 250 | Slow EMA half-life in milliseconds |
| `recency_halflife_days` | {0, 3, 5, 7} | categorical | Sample weight recency half-life in days (0 = uniform) |

### Risk Parameters (fixed defaults)

| Name | Default | Description |
|---|---|---|
| `max_spread_to_trade` | 1.5 ticks | Maximum BBO spread allowed for entry |
| `max_daily_loss_ticks` | 10,000 | Daily loss limit in ticks before halting |
| `max_trades_per_minute` | 30 | Rate limit per minute |
| `max_consecutive_losses` | 1,000 | Consecutive loss limit |
| `no_trade_open_minutes` | 5 | Blackout after market open |
| `no_trade_close_minutes` | 10 | Blackout before market close |
| `equity_fraction` | 0.80 | Fraction of account equity per trade |
| `initial_capital` | $100,000 | Backtest starting capital |
| `software_latency_ms` | 200 | Simulated execution latency for label construction |

### LightGBM Model Parameters (fixed defaults)

| Name | Default | Description |
|---|---|---|
| `num_boost_round` | 500 | Maximum boosting iterations |
| `early_stopping_rounds` | 300 | Patience for validation-based early stopping |
| `learning_rate` | 0.03 | Gradient descent step size |
| `num_leaves` | 31 | Maximum leaves per tree |
| `max_depth` | 6 | Maximum tree depth |
| `min_data_in_leaf` | 20 | Minimum samples per leaf |
| `feature_fraction` | 0.85 | Column subsampling ratio per tree |
| `bagging_fraction` | 0.8 | Row subsampling ratio per iteration |
| `lambda_l2` | 1.0 | L2 regularisation |
