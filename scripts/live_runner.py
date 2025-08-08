#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd

# Ensure src on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from lob_mvp.collector import OrderBookCollector  # noqa: E402
from lob_mvp.features import add_microstructure_features, select_feature_matrix  # noqa: E402
from lob_mvp.model import load_model  # noqa: E402


def utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live inference and simulation with cost-aware gating")
    p.add_argument("--symbol", type=str, default="BTC/USDT")
    p.add_argument("--model_path", type=str, default=str(PROJECT_ROOT / "outputs" / "lob_mvp" / "huber_edge_reg.joblib"))
    p.add_argument("--k_ahead", type=int, default=15)
    p.add_argument("--fetch_interval_s", type=float, default=0.5)
    p.add_argument("--depth_levels", type=int, default=10)
    p.add_argument("--duration_s", type=float, default=600.0, help="Total live run duration")

    # Gating and execution
    p.add_argument("--edge_margin_bps", type=float, default=1.5)
    p.add_argument("--max_spread_bps", type=float, default=1.0)
    p.add_argument("--slippage_bps", type=float, default=1.0)
    p.add_argument("--fee_bps", type=float, default=0.5)
    p.add_argument("--exit_price_mode", type=str, choices=["mid", "quote"], default="quote")
    # Risk controls / regime filters
    p.add_argument("--max_open_trades", type=int, default=1)
    p.add_argument("--cooldown_s", type=float, default=5.0)
    p.add_argument("--require_regime_agreement", action="store_true")
    p.add_argument("--regime_eps_bps", type=float, default=0.5)
    # Status logging
    p.add_argument("--status_interval_s", type=float, default=5.0, help="Print status every N seconds")

    p.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "lob_mvp"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = load_model(Path(args.model_path))

    # Collector (polling public REST)
    collector = OrderBookCollector(
        symbol=args.symbol,
        exchange_id="binance",
        depth_levels=args.depth_levels,
        out_dir=out_dir,
    )

    # Live buffers
    raw_rows: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    last_close_time: float = 0.0
    last_status_time: float = 0.0

    start_ts = time.time()
    end_ts = start_ts + args.duration_s

    print(f"Starting live runner for {args.symbol} until {utc_iso(end_ts)}")

    while time.time() < end_ts:
        snap = collector._fetch_snapshot()
        if snap is None:
            time.sleep(args.fetch_interval_s)
            continue
        raw_rows.append(snap.__dict__)

        # Build features on the fly for the latest snapshot
        df = pd.DataFrame(raw_rows)
        df_feat = add_microstructure_features(df, short_window=20)
        X = select_feature_matrix(df_feat)

        # Need enough history to form features; also enough future for exiting trades later
        now = time.time()
        if len(X) >= 20:
            x_last = X.iloc[[-1]]
            pred_bps = float(model.predict(x_last)[0])
            spread_bps = float(df_feat["spread_bps"].iloc[-1])
            cost_bps = spread_bps / 2.0 + args.slippage_bps + args.fee_bps
            micro_dev = float(((df_feat["microprice"] - df_feat["mid_price"]) / df_feat["mid_price"]).iloc[-1] * 1e4)

            # Trade decision (both sides considered)
            side: Optional[str] = None
            long_ok = pred_bps >= (cost_bps + args.edge_margin_bps)
            short_ok = pred_bps <= -(cost_bps + args.edge_margin_bps)
            spread_ok = (args.max_spread_bps is None) or (spread_bps <= args.max_spread_bps)

            regime_ok_long = True
            regime_ok_short = True
            if args.require_regime_agreement:
                regime_ok_long = micro_dev >= args.regime_eps_bps
                regime_ok_short = micro_dev <= -args.regime_eps_bps

            open_count = sum(1 for t in trades if t["status"] == "OPEN")
            cooldown_ok = (time.time() - last_close_time) >= args.cooldown_s

            if open_count < args.max_open_trades and cooldown_ok and spread_ok:
                if long_ok and regime_ok_long:
                    side = "LONG"
                elif short_ok and regime_ok_short:
                    side = "SHORT"

            # Periodic status even if no trade
            if now - last_status_time >= args.status_interval_s:
                bid = float(df_feat["bid_price"].iloc[-1])
                ask = float(df_feat["ask_price"].iloc[-1])
                print(
                    f"STATUS {utc_iso(now)} bid={bid:.2f} ask={ask:.2f} spread_bps={spread_bps:.2f} "
                    f"pred_bps={pred_bps:.2f} cost_bps={cost_bps:.2f} micro_dev_bps={micro_dev:.2f} "
                    f"long_ok={long_ok and regime_ok_long and spread_ok} short_ok={short_ok and regime_ok_short and spread_ok} "
                    f"open={open_count}/{args.max_open_trades} cooldown_ok={cooldown_ok}"
                )
                last_status_time = now

            if side is not None:
                entry_bid = float(df_feat["bid_price"].iloc[-1])
                entry_ask = float(df_feat["ask_price"].iloc[-1])
                trade = {
                    "open_index": len(df_feat) - 1,
                    "timestamp_ms": int(df_feat["timestamp_ms"].iloc[-1]),
                    "iso": utc_iso(time.time()),
                    "side": side,
                    "pred_edge_bps": pred_bps,
                    "spread_bps": spread_bps,
                    "cost_bps": cost_bps,
                    "entry_bid": entry_bid,
                    "entry_ask": entry_ask,
                    "status": "OPEN",
                }
                trades.append(trade)
                print(f"OPEN {side} pred={pred_bps:.2f}bps cost={cost_bps:.2f}bps spread={spread_bps:.2f}bps")

        else:
            # Warm-up status until we have enough snapshots
            if now - last_status_time >= args.status_interval_s:
                bid = float(df_feat["bid_price"].iloc[-1]) if len(df_feat) else float("nan")
                ask = float(df_feat["ask_price"].iloc[-1]) if len(df_feat) else float("nan")
                spread_bps = float(df_feat["spread_bps"].iloc[-1]) if len(df_feat) else float("nan")
                print(
                    f"STATUS {utc_iso(now)} warming_up snapshots={len(X)}/20 bid={bid:.2f} ask={ask:.2f} spread_bps={spread_bps:.2f}"
                )
                last_status_time = now

        # Resolve trades that have matured k snapshots
        resolved = []
        for tr in trades:
            if tr["status"] != "OPEN":
                continue
            open_idx = tr["open_index"]
            exit_idx = open_idx + args.k_ahead
            if exit_idx < len(df_feat):
                if args.exit_price_mode == "quote":
                    exit_price = float(df_feat["bid_price"].iloc[exit_idx]) if tr["side"] == "LONG" else float(df_feat["ask_price"].iloc[exit_idx])
                else:
                    exit_price = float(df_feat["mid_price"].iloc[exit_idx])

                slip = args.slippage_bps * 1e-4
                fee = args.fee_bps * 1e-4
                if tr["side"] == "LONG":
                    entry = tr["entry_ask"] * (1 + slip) * (1 + fee)
                    exitp = exit_price * (1 - slip) * (1 - fee)
                    pnl = exitp - entry
                    entry_ref = tr["entry_ask"]
                else:
                    entry = tr["entry_bid"] * (1 - slip) * (1 - fee)
                    exitp = exit_price * (1 + slip) * (1 + fee)
                    pnl = entry - exitp
                    entry_ref = tr["entry_bid"]

                pnl_bps = pnl / entry_ref * 1e4
                tr.update({
                    "close_index": exit_idx,
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "pnl_bps": pnl_bps,
                    "status": "CLOSED",
                })
                print(f"CLOSE {tr['side']} pnl={pnl_bps:.2f}bps")
                resolved.append(tr)
                last_close_time = time.time()

        # Write resolved trades incrementally
        if resolved:
            csv_path = out_dir / f"live_trades_{args.symbol.replace('/', '')}.csv"
            pd.DataFrame(resolved).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)

        time.sleep(max(args.fetch_interval_s, 0.0))

    # Summary
    df_trades = pd.DataFrame(t for t in trades if t["status"] == "CLOSED")
    if not df_trades.empty:
        total = float(df_trades["pnl"].sum())
        hit = float((df_trades["pnl"] > 0).mean())
        avg = float(df_trades["pnl"].mean())
        print(f"SUMMARY trades={len(df_trades)} hit={hit:.2f} avg={avg:.6f} total={total:.6f}")
    else:
        print("No closed trades during this live session.")


if __name__ == "__main__":
    main()
