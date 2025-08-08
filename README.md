# Crypto Microstructure Market-Making MVP

Collect live/historical Binance order-book snapshots (free), build microstructure features, train cost-aware models, and simulate conservative execution to report transaction-adjusted PnL and risk. Includes a live runner for real-time inference/testing.

## Quick start

1) Install deps (virtualenv recommended):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

2) Collect a short snapshot file (sanity check):

```bash
PYTHONPATH=src python scripts/collect_snapshots.py \
  --symbol BTC/USDT \
  --duration_s 120 \
  --fetch_interval_s 0.5 \
  --depth_levels 10 \
  --out_dir outputs/lob_mvp
```

3) Train cost-aware Huber and simulate (recommended baseline):

```bash
PYTHONPATH=src python scripts/train_and_simulate.py \
  --data_path outputs/lob_mvp \
  --model_type huber \
  --k_ahead 15 \
  --label_eps_bps 2.0 \
  --simulate_on test \
  --edge_margin_bps 1.5 \
  --max_spread_bps 1.5 \
  --exit_price_mode quote \
  --slippage_bps 1.0 \
  --fee_bps 0.5 \
  --verbose
```

Outputs in `outputs/lob_mvp/`:
- `report_test.png`: equity, per-trade PnL histogram, rolling PnL, predicted vs realized, decile analysis.
- `equity_curve_test.png`: equity-only chart.
- Model artifact(s): e.g., `huber_edge_reg.joblib`.

## Longer collections (recommended)

Run for hours and rotate files every 5 minutes:

```bash
PYTHONPATH=src python scripts/collect_continuous.py \
  --symbol BTC/USDT \
  --duration_s 21600 \
  --rotate_every_s 300 \
  --fetch_interval_s 0.5 \
  --depth_levels 10 \
  --out_dir outputs/lob_mvp
```

Then re-train on the entire directory (files are concatenated and time-sorted):

```bash
PYTHONPATH=src python scripts/train_and_simulate.py \
  --data_path outputs/lob_mvp \
  --model_type huber \
  --k_ahead 15 \
  --label_eps_bps 2.0 \
  --simulate_on test \
  --edge_margin_bps 1.5 \
  --max_spread_bps 1.5 \
  --exit_price_mode quote \
  --slippage_bps 1.0 \
  --fee_bps 0.5 \
  --verbose
```

## Live runner (real-time inference/testing)

Run live with the same rules as backtest. Logs OPEN/CLOSE events and periodic STATUS lines, and appends trades to `outputs/lob_mvp/live_trades_<symbol>.csv`.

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

Tips:
- Increase `--edge_margin_bps` and tighten `--max_spread_bps` to trade fewer, higher-quality signals.
- For diagnostic (separate signal from execution), try `--exit_price_mode mid` briefly.

## How it works (high level)

- Data: public Binance book snapshots via `ccxt` (no key). Saved to Parquet/JSON.
- Features: spread_bps, imbalance, depth_imbalance, microprice and deviation, short VWAP deviation, depth pressure, 1/5-step deltas, mid-return.
- Labels: classification with a neutral band (±eps bps) and regression target (future move in bps).
- Models:
  - Logistic (probability; good for F1 reporting, not cost-aware).
  - Huber regression (predict bps; used with cost-aware gating for PnL).
- Trading policy: Trade only if |pred_bps| ≥ spread_bps/2 + slippage_bps + fee_bps + edge_margin_bps; direction = sign(pred_bps); optional spread cap and regime filter; exit at next mid or quote.

## CLI options (most useful)

- Collection: `--duration_s`, `--rotate_every_s`, `--fetch_interval_s`, `--depth_levels`.
- Labeling: `--k_ahead` (10–20), `--label_eps_bps` (1.5–2.0).
- Training: `--model_type {logit|huber}`, `--verbose`.
- Gating (sim/live): `--edge_margin_bps`, `--max_spread_bps`, `--exit_price_mode {mid|quote}`, `--slippage_bps`, `--fee_bps`.
- Live risk/diagnostics: `--max_open_trades`, `--cooldown_s`, `--require_regime_agreement`, `--regime_eps_bps`, `--status_interval_s`.

## What's inside

- `src/lob_mvp/collector.py`: Snapshot collector using ccxt.
- `src/lob_mvp/features.py`: Microstructure features (including microprice, pressure, deltas).
- `src/lob_mvp/labels.py`: Next-k labels (with neutral band) and regression target (future bps).
- `src/lob_mvp/model.py`: Logistic baseline; Huber and LightGBM regression (optional) with save/load.
- `src/lob_mvp/sim.py`: Execution simulators (classification and edge-based), supports quote/mid exit, per-trade diagnostics, metrics.
- `scripts/collect_snapshots.py`: Single-file collector.
- `scripts/collect_continuous.py`: Long-run rotating collector.
- `scripts/train_and_simulate.py`: Train + simulate + rich report.
- `scripts/live_runner.py`: Live inference/testing with risk controls and status prints.

## Note

- Educational MVP; not production trading code.
