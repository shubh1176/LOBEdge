# LOBEdge — Cost‑Aware Crypto Microstructure Market‑Making MVP

LOBEdge is an end‑to‑end prototype that ingests free Binance top‑of‑book (TOB) data, engineers microstructure features, trains execution‑aware models, and simulates conservative fills with full PnL and risk reporting. It also includes a live inference runner with gating and safety rails.

## Purpose
- Build a realistic, execution‑aware alpha pipeline at ultra‑short horizons where fees/slippage dominate.
- Demonstrate microstructure thinking (TOB features, queue pressure, microprice) and pragmatic engineering (data, modeling, simulation, live).
- Answer the core question: “Does the signal clear costs?” via cost‑aware gating and conservative fill assumptions.

## Architecture Overview
- Data ingestion: `ccxt` pulls TOB snapshots (best bid/ask, sizes, depth aggregates) at 2 Hz by default.
- Feature pipeline: `src/lob_mvp/features.py` computes spread/imbalance/microprice/pressure and deltas.
- Labels/targets: `src/lob_mvp/labels.py` provides classification labels with a neutral band and a regression target (future move in bps).
- Models: `src/lob_mvp/model.py` implements a logistic baseline and a cost‑aware Huber regression (LightGBM optional).
- Execution simulator: `src/lob_mvp/sim.py` trades only when predicted edge ≥ cost+margin; exits at next mid or quote; computes per‑trade PnL and equity.
- Orchestration scripts: `scripts/train_and_simulate.py` (batch) and `scripts/live_runner.py` (real‑time) with CLI.
- Storage/outputs: Parquet/JSON snapshots, model artifacts (`.joblib`), plots (`report_*.png`), and CSV trade logs.

Tech stack: Python 3.11, pandas/numpy, scikit‑learn, ccxt, matplotlib, joblib. Optional: LightGBM/XGBoost.

## Core Features
- Microstructure features (TOB‑focused)
  - Spread (bps), TOB imbalance, depth imbalance and depth pressure (L1–L10 sums).
  - Microprice and microprice deviation (bps); short VWAP deviation.
  - Deltas over 1/5 snapshots for imbalance, spread, microprice dev, pressure; mid‑return.
- Labels/targets
  - Classification with neutral band ±eps bps (drops micro‑noise); regression target is next‑k mid‑move in bps.
- Cost‑aware execution gating
  - Break‑even bps = spread_bps/2 + slippage_bps + fee_bps; trade only if |pred_bps| ≥ break‑even + margin.
  - Optional spread cap and regime agreement via `microprice_dev_bps`.
- Conservative simulator
  - Exit at next quote (bid for longs, ask for shorts) or mid; applies slippage + fees both legs.
  - Outputs trade table with predicted edge, spread/cost, and realized PnL (bps and price units).
- Live runner
  - Same gating in real time; `--max_open_trades`, `--cooldown_s`, optional regime filter; periodic `STATUS` lines when no trade.

## Data Flow
1) Collect snapshots → 2) Compute features → 3) Create labels/targets → 4) Train model → 5) Gate trades by edge vs cost → 6) Simulate fills → 7) Plot/report → 8) (Optionally) run live.

Example gating logic (regression path):
```python
cost_bps = (df["spread_bps"] / 2.0) + slippage_bps + fee_bps
long_ok  = (pred_bps >= cost_bps + margin_bps) & (df["spread_bps"] <= max_spread_bps)
short_ok = (pred_bps <= -(cost_bps + margin_bps)) & (df["spread_bps"] <= max_spread_bps)
```

## Quantitative Results (representative runs)
- Collection throughput: 0.5 s polling → ≈7,200 snapshots/hour; continuous collector rotates files every 5 minutes and runs for hours.
- Backtest (Huber, k=15, eps=2.0 bps, margin=1.5 bps, spread cap=1.5 bps, quote exit):
  - After neutral filtering: overall n≈301, test n≈61.
  - Gating diagnostics (test): avg_pred_bps≈3.51 vs avg_cost_bps≈1.50.
  - Trades=11, hit rate=1.00, total PnL≈+336 (price units), per‑trade PnL≈+2.6 bps (similar across trades).
- Sensitivity (looser gating, same data):
  - Margin=0.5 bps, spread cap=2.5 bps → Trades↑ but total PnL negative (costs/regime overwhelm small edges).
- Classification baseline (logit, proba threshold=0.65):
  - Test accuracy≈0.46, class‑1 F1≈0.56; simulator PnL negative (shows need for cost‑aware gating at ultra‑short horizons).

Interpretation: small predicted edges must exceed cost reliably; the gating policy turns a weak directional signal into a tradable one under conservative fills.

## Live Runner Behavior
- Logs `OPEN`/`CLOSE` with predicted edge, spread, cost, and realized PnL (bps). `STATUS` lines show live bid/ask, spread_bps, predicted edge, cost, microprice_dev_bps, and feasibility of long/short.
- Risk controls prevent stacking (`--max_open_trades`) and enforce a cool‑down. Optional regime filter requires `microprice_dev_bps` sign agreement.

Example live command:
```bash
PYTHONPATH=src python scripts/live_runner.py \
  --symbol BTC/USDT \
  --model_path outputs/lob_mvp/huber_edge_reg.joblib \
  --k_ahead 15 \
  --fetch_interval_s 0.5 \
  --duration_s 900 \
  --edge_margin_bps 3.0 \
  --max_spread_bps 1.0 \
  --exit_price_mode quote \
  --slippage_bps 1.0 \
  --fee_bps 0.5 \
  --max_open_trades 1 \
  --cooldown_s 5 \
  --require_regime_agreement \
  --regime_eps_bps 0.5 \
  --status_interval_s 5
```

## Technical Achievements
- Execution‑aware modeling: cost‑aware regression with explicit break‑even + margin gating; conservative quote‑based exits validate robustness.
- Microstructure feature set: microprice/pressure/deltas improve stability vs raw TOB; neutral‑band labels reduce noise.
- Data integrity and alignment: neutral filtering applied consistently to `X`, `y`, and the simulator’s dataframe to prevent label leakage/misalignment.
- Reporting: rich `report_*.png` (equity, histograms, rolling PnL, predicted‑vs‑realized, deciles) enables rapid diagnostics; printed trade tables aid forensic checks.
- Live safety: regime filter and simple position management guard against stacking during adverse regimes; periodic status logs confirm liveness and gating.
- Scalability: multi‑hour collection with 5‑minute rotation; trainer ingests a directory of Parquets (time‑sorts, concatenates) for re‑training.

## Development Highlights
- Modularity: clean separation of ingestion (`collector.py`), features (`features.py`), labels (`labels.py`), models (`model.py`), simulation (`sim.py`), and runners (`scripts/*`).
- Reproducibility: deterministic CLI scripts; model artifacts versioned; outputs in a structured directory.
- Performance: inference/training overhead negligible relative to 0.5 s polling; vectorized feature computation; minimal allocations in sim.
- Reliability: try/except around exchange calls; neutral‑band safeguards; alignment checks; `.gitignore` keeps artifacts out of VCS.
- Observability: gating diagnostics (avg_pred vs avg_cost), trade tables, plots, and live `STATUS` logs.

## Key Skills Demonstrated
- microstructure: TOB feature engineering (microprice, imbalance, depth pressure), neutral‑band labeling, regime filters, cost‑aware decisioning.
- Statistical modeling: logistic classification; robust Huber regression; probability/edge thresholding; walk‑forward split; diagnostics (deciles, predicted‑vs‑realized).
- Execution/risk: explicit modeling of fees/slippage/half‑spread; quote/mid exit selection; gating, spread caps, positional cooldown.
- Data engineering: real‑time ingestion via `ccxt`; multi‑hour rotating collection; Parquet storage; time‑sorted concatenation.
- Software engineering: modular package design, CLI automation, plotting/reporting, error handling, `.gitignore`, reproducible outputs.

---
This MVP is intentionally small but faithful to real‑world constraints: it integrates microstructure features, execution‑aware modeling, and conservative simulation to answer the only question that matters at ultra‑short horizons—does the signal beat costs?
