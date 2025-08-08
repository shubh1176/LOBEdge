#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from lob_mvp.collector import OrderBookCollector  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Binance order book snapshots (top-of-book)")
    p.add_argument("--symbol", type=str, default="BTC/USDT")
    p.add_argument("--duration_s", type=float, default=120.0)
    p.add_argument("--fetch_interval_s", type=float, default=0.5)
    p.add_argument("--depth_levels", type=int, default=10)
    p.add_argument("--exchange_id", type=str, default="binance")
    p.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "lob_mvp"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    collector = OrderBookCollector(
        symbol=args.symbol,
        exchange_id=args.exchange_id,
        depth_levels=args.depth_levels,
        out_dir=Path(args.out_dir),
    )

    df = collector.collect(duration_s=args.duration_s, fetch_interval_s=args.fetch_interval_s)
    path = collector.save(df)
    print(f"Saved snapshots to: {path}")


if __name__ == "__main__":
    main()
