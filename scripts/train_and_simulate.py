#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure src is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from lob_mvp.features import add_microstructure_features, select_feature_matrix  # noqa: E402
from lob_mvp.labels import make_next_k_move_labels, future_move_bps  # noqa: E402
from lob_mvp.model import (
    load_model,
    train_logistic_baseline,
    train_huber_regression,
    train_lightgbm_regression,
    time_series_train_test_split,
)  # noqa: E402
from lob_mvp.sim import run_execution_simulator, run_edge_based_simulator  # noqa: E402


def find_latest_parquet(data_dir: Path) -> Optional[Path]:
    candidates = sorted(data_dir.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def load_many_parquets(paths: List[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        try:
            frames.append(pd.read_parquet(p))
        except Exception as e:
            print(f"Skipping {p}: {e}")
    if not frames:
        raise FileNotFoundError("No valid parquet files to load")
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp_ms").reset_index(drop=True)
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a logistic baseline and run execution simulation")
    p.add_argument(
        "--data_path",
        type=str,
        default="latest",
        help="Parquet path, directory, or 'latest'. If a directory, all *.parquet inside are concatenated",
    )
    p.add_argument("--k_ahead", type=int, default=5)
    p.add_argument(
        "--label_eps_bps",
        type=float,
        default=0.5,
        help="Neutral band in bps for label creation; moves within [-eps, eps] are neutral and dropped",
    )
    p.add_argument("--slippage_bps", type=float, default=1.5)
    p.add_argument("--fee_bps", type=float, default=1.0)
    p.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "lob_mvp"))
    p.add_argument(
        "--simulate_on",
        type=str,
        choices=["test", "train", "all"],
        default="test",
        help="Which split to simulate on",
    )
    p.add_argument(
        "--proba_threshold",
        type=float,
        default=0.55,
        help="Confidence threshold for taking trades; between 0.5 and 1.0",
    )
    p.add_argument(
        "--model_type",
        type=str,
        choices=["logit", "huber", "lgb"],
        default="logit",
        help="Classification (logit) or regression (huber/lgb) model",
    )
    p.add_argument("--edge_margin_bps", type=float, default=0.0, help="Extra margin above cost for regression gating")
    p.add_argument("--max_spread_bps", type=float, default=None, help="Skip trades if spread exceeds this (bps)")
    p.add_argument("--allow_long", action="store_true", help="Allow long trades in regression sim")
    p.add_argument("--allow_short", action="store_true", help="Allow short trades in regression sim")
    p.add_argument("--verbose", action="store_true", help="Print verbose training and gating diagnostics")
    p.add_argument("--exit_price_mode", type=str, choices=["mid", "quote"], default="mid", help="Exit at next mid or quote")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.data_path == "latest":
        data_path = find_latest_parquet(out_dir)
        if data_path is None:
            raise FileNotFoundError(f"No parquet files found under {out_dir}")
        df = pd.read_parquet(data_path)
    else:
        data_path = Path(args.data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")
        if data_path.is_dir():
            files = sorted(data_path.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"No parquet files in directory: {data_path}")
            df = load_many_parquets(files)
        else:
            df = pd.read_parquet(data_path)

    df_feat = add_microstructure_features(df, short_window=20)
    # Create targets
    y_raw = make_next_k_move_labels(
        df_feat, k_ahead=args.k_ahead, eps_bps=args.label_eps_bps, neutral_as_nan=True
    )
    y_move_bps = future_move_bps(df_feat, k_ahead=args.k_ahead)
    # Build features and apply the same mask to keep alignment
    X0 = select_feature_matrix(df_feat)
    # Ensure equal length before masking
    n0 = min(len(X0), len(y_raw))
    X0 = X0.iloc[:n0]
    y_raw = y_raw.iloc[:n0]
    mask = y_raw.notna()
    X_aligned = X0.loc[mask].reset_index(drop=True)
    y_aligned = y_raw.loc[mask].astype(int).reset_index(drop=True)
    y_move_aligned = y_move_bps.iloc[:n0].loc[mask].reset_index(drop=True)
    df_aligned = df_feat.iloc[:n0].loc[mask].reset_index(drop=True)

    # Print label balance diagnostics
    n_total = len(y_aligned)
    split_index = int(n_total * 0.8)
    y_train = y_aligned.iloc[:split_index]
    y_test = y_aligned.iloc[split_index:]

    def _balance(s: pd.Series) -> str:
        if len(s) == 0:
            return "empty"
        pct1 = 100.0 * float((s == 1).mean())
        return f"n={len(s)}, pct_class1={pct1:.1f}%"

    print("Label balance:")
    print(f"- overall: {_balance(y_aligned)}")
    print(f"- train:   {_balance(y_train)}")
    print(f"- test:    {_balance(y_test)}")

    if args.model_type == "logit":
        results = train_logistic_baseline(X_aligned, y_aligned, out_dir=out_dir)
        print(f"Train acc: {results.accuracy_train:.4f} | Test acc: {results.accuracy_test:.4f}")
        print(results.report_test)
        model = load_model(results.model_path)
    elif args.model_type == "huber":
        reg = train_huber_regression(X_aligned, y_move_aligned, out_dir=out_dir)
        print(f"Train MAE: {reg.train_mae:.4f} | Test MAE: {reg.test_mae:.4f}")
        model = load_model(reg.model_path)
        # Optional classification metrics from regression sign
        if args.verbose:
            X_tr, X_te, y_tr_cls, y_te_cls = time_series_train_test_split(X_aligned, y_aligned, test_fraction=0.2)
            from sklearn.metrics import classification_report, accuracy_score
            y_tr_hat = (pd.Series(model.predict(X_tr), index=X_tr.index) > 0).astype(int)
            y_te_hat = (pd.Series(model.predict(X_te), index=X_te.index) > 0).astype(int)
            print(f"Reg->Cls Train acc: {accuracy_score(y_tr_cls, y_tr_hat):.4f}")
            print(f"Reg->Cls Test  acc: {accuracy_score(y_te_cls, y_te_hat):.4f}")
            print(classification_report(y_te_cls, y_te_hat))
    else:
        reg = train_lightgbm_regression(X_aligned, y_move_aligned, out_dir=out_dir)
        if reg is None:
            raise RuntimeError("LightGBM not available; install lightgbm or use --model_type huber")
        print(f"Train MAE: {reg.train_mae:.4f} | Test MAE: {reg.test_mae:.4f}")
        model = load_model(reg.model_path)
    simulate_on = args.simulate_on

    if simulate_on == "all":
        X_sim = X_aligned
        df_sim = df_aligned
    elif simulate_on == "train":
        X_sim = X_aligned.iloc[:split_index]
        df_sim = df_aligned.iloc[:split_index]
    else:  # test
        X_sim = X_aligned.iloc[split_index:]
        df_sim = df_aligned.iloc[split_index:]

    if args.model_type == "logit":
        proba = model.predict_proba(X_sim)
        proba_up = pd.Series(proba[:, 1], index=X_sim.index)
        thr = float(args.proba_threshold)
        thr = min(max(thr, 0.5), 0.99)
        y_pred = pd.Series(index=X_sim.index, dtype=float)
        y_pred.loc[proba_up >= thr] = 1
        y_pred.loc[proba_up <= (1 - thr)] = 0
        sim = run_execution_simulator(
            df=df_sim,
            y_pred=y_pred,
            k_ahead=args.k_ahead,
            slippage_bps=args.slippage_bps,
            fee_bps=args.fee_bps,
        )
    else:
        y_pred_bps = pd.Series(model.predict(X_sim), index=X_sim.index)
        # Verbose gating diagnostics
        if args.verbose:
            cost_bps = (df_sim["spread_bps"] / 2.0).fillna(0) + args.slippage_bps + args.fee_bps
            margin = float(args.edge_margin_bps)
            spread_ok = True if args.max_spread_bps is None else (df_sim["spread_bps"] <= args.max_spread_bps)
            go_long = (y_pred_bps >= (cost_bps + margin)) & spread_ok
            go_short = (y_pred_bps <= -(cost_bps + margin)) & spread_ok
            trades_mask = go_long | go_short
            print("Gating diagnostics:")
            print(f"- candidates: {len(y_pred_bps)} | trades: {int(trades_mask.sum())}")
            if trades_mask.any():
                print(
                    f"- avg_pred_bps(traded): {y_pred_bps[trades_mask].mean():.3f} | avg_cost_bps(traded): {cost_bps[trades_mask].mean():.3f}"
                )
                print(f"- long: {int(go_long.sum())} | short: {int(go_short.sum())}")
        sim = run_edge_based_simulator(
            df=df_sim,
            y_pred_bps=y_pred_bps,
            k_ahead=args.k_ahead,
            slippage_bps=args.slippage_bps,
            fee_bps=args.fee_bps,
            margin_bps=float(args.edge_margin_bps),
            allow_long=True,
            allow_short=True,
            max_spread_bps=float(args.max_spread_bps) if args.max_spread_bps is not None else None,
            exit_price_mode=args.exit_price_mode,
        )

    print("Simulation metrics:")
    for k, v in sim.metrics.items():
        print(f"- {k}: {v:.6f}" if isinstance(v, float) else f"- {k}: {v}")

    # Print detailed trade table when verbose
    if args.verbose and not sim.trades.empty:
        # Choose columns based on model type/available fields
        reg_cols = {"timestamp_ms", "side", "pred_edge_bps", "spread_bps", "cost_bps", "pnl_bps"}
        if reg_cols.issubset(set(sim.trades.columns)):
            print("First 10 trades (timestamp_ms, side, pred_edge_bps, spread_bps, cost_bps, pnl_bps):")
            print(sim.trades[list(reg_cols)].head(10).to_string(index=False))
        else:
            base_cols = ["timestamp_ms", "side", "entry_bid", "entry_ask", "pnl"]
            available_cols = [c for c in base_cols if c in sim.trades.columns]
            print(f"First 10 trades ({', '.join(available_cols)}):")
            print(sim.trades[available_cols].head(10).to_string(index=False))

    # Comprehensive report figure
    trades = sim.trades.copy()
    if not trades.empty:
        # Approximate PnL in bps using side-dependent entry price
        entry_price = np.where(trades["side"] == "LONG", trades["entry_ask"], trades["entry_bid"])  # type: ignore
        pnl_bps = trades["pnl"].to_numpy() / np.array(entry_price) * 1e4
    else:
        pnl_bps = np.array([])

    cols = 2 if args.model_type == "logit" else 3
    fig, axes = plt.subplots(2, cols, figsize=(14, 8))
    axes = np.atleast_2d(axes)

    # Equity curve
    ax = axes[0, 0]
    ax.plot(sim.equity_curve.values)
    ax.set_title("Equity Curve (Conservative Execution)")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative PnL (price units)")
    # Annotate key metrics
    metrics_text = (
        f"trades={int(sim.metrics['num_trades'])}\n"
        f"hit={sim.metrics['hit_rate']:.2f} avg={sim.metrics['avg_pnl']:.2f} std={sim.metrics['std_pnl']:.2f}\n"
        f"sharpe/tr={sim.metrics['sharpe_per_trade']:.2f} total={sim.metrics['total_pnl']:.2f}"
    )
    ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))

    # Histogram of per-trade PnL
    ax = axes[0, 1]
    if len(pnl_bps):
        ax.hist(pnl_bps, bins=20, color="#6699cc", edgecolor="#335577")
        ax.axvline(np.mean(pnl_bps), color="red", linestyle="--", label=f"mean={np.mean(pnl_bps):.1f} bps")
        ax.legend()
    ax.set_title("Per-Trade PnL (bps)")
    ax.set_xlabel("PnL (bps)")
    ax.set_ylabel("Count")

    # Rolling average PnL
    ax = axes[1, 0]
    if len(pnl_bps):
        window = max(5, min(20, len(pnl_bps)//4))
        roll = pd.Series(pnl_bps).rolling(window, min_periods=1).mean()
        ax.plot(roll.values)
        ax.set_title(f"Rolling Avg PnL (window={window})")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Avg PnL (bps)")

    if args.model_type != "logit":
        # Regression-specific: predicted edge vs realized pnl bps
        ax = axes[1, 1]
        if not trades.empty:
            # Try to merge predicted edges if present in trades (added by simulator)
            if "pred_edge_bps" in trades.columns:
                ax.scatter(trades["pred_edge_bps"], pnl_bps, alpha=0.6)
                ax.set_xlabel("Predicted edge (bps)")
            else:
                ax.scatter(range(len(pnl_bps)), pnl_bps, alpha=0.6)
                ax.set_xlabel("Trade index")
            ax.set_ylabel("Realized PnL (bps)")
            ax.set_title("Predicted vs Realized (bps)")

        # Decile analysis of predicted edge
        ax = axes[0, 2]
        if not trades.empty and "pred_edge_bps" in trades.columns:
            preds = pd.Series(trades["pred_edge_bps"])  # type: ignore
            q = np.linspace(0, 1, 11)
            bins = preds.quantile(q).unique()
            bins[0] = -np.inf
            bins[-1] = np.inf
            cats = pd.cut(preds, bins=bins, include_lowest=True)
            df_dec = pd.DataFrame({"cat": cats, "pnl_bps": pnl_bps}).groupby("cat").mean()
            df_dec.plot(kind="bar", legend=False, ax=ax, color="#88cc88")
            ax.set_title("Avg PnL (bps) by Pred Edge Decile")
            ax.set_xlabel("Pred edge decile")
            ax.set_ylabel("Avg PnL (bps)")
        else:
            ax.axis("off")
    else:
        # For logit, leave the extra panel blank
        if cols == 3:
            axes[0, 2].axis("off")
            axes[1, 1].axis("off")

    # Training summary in suptitle
    if args.model_type == "logit":
        title_suffix = f" | acc_test={results.accuracy_test:.3f}"
    else:
        title_suffix = f" | MAE_test={reg.test_mae:.3f}"
    fig.suptitle(f"Sim Report ({simulate_on}){title_suffix}")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    suffix = f"_{simulate_on}"
    plot_path = out_dir / f"report{suffix}.png"
    fig.savefig(plot_path)
    print(f"Saved report to: {plot_path}")


if __name__ == "__main__":
    main()
