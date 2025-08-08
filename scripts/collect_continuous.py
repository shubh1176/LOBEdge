#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure src is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from lob_mvp.collector import OrderBookCollector  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuously collect order book snapshots with rotation")
    p.add_argument("--symbol", type=str, default="BTC/USDT")
    p.add_argument("--duration_s", type=float, default=3600.0, help="Total duration to run")
    p.add_argument("--rotate_every_s", type=float, default=300.0, help="Save/rotate every N seconds")
    p.add_argument("--fetch_interval_s", type=float, default=0.5)
    p.add_argument("--depth_levels", type=int, default=10)
    p.add_argument("--exchange_id", type=str, default="binance")
    p.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "lob_mvp"))
    return p.parse_args()


def fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    collector = OrderBookCollector(
        symbol=args.symbol,
        exchange_id=args.exchange_id,
        depth_levels=args.depth_levels,
        out_dir=out_dir,
    )

    end_time = time.time() + args.duration_s
    while time.time() < end_time:
        chunk_start = time.time()
        # Collect until rotate time window elapses
        df = collector.collect(
            duration_s=max(args.rotate_every_s - 0.01, 0.0),
            fetch_interval_s=args.fetch_interval_s,
        )
        if not df.empty:
            # Save with UTC timestamp suffix for easier sorting
            start_iso = fmt_ts(chunk_start)
            base = f"snapshots_{args.symbol.replace('/', '')}_{start_iso}"
            parquet_path = out_dir / f"{base}.parquet"
            json_path = out_dir / f"{base}.json"
            df.to_parquet(parquet_path, index=False)
            df.to_json(json_path, orient="records", lines=True)
            print(f"Saved chunk: {parquet_path}")
        else:
            print("Warning: empty chunk (no snapshots)")

    print("Continuous collection finished")


if __name__ == "__main__":
    main()
