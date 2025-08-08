from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import ccxt  # type: ignore
import pandas as pd

from .config import OUTPUT_DIR


@dataclass
class Snapshot:
    timestamp_ms: int
    bid_price: float
    bid_size: float
    ask_price: float
    ask_size: float
    mid_price: float
    spread_abs: float
    depth_bid_sum: float
    depth_ask_sum: float


class OrderBookCollector:
    def __init__(
        self,
        symbol: str,
        exchange_id: str = "binance",
        depth_levels: int = 10,
        out_dir: Path | None = None,
    ) -> None:
        self.symbol = symbol
        self.exchange_id = exchange_id
        self.depth_levels = depth_levels
        self.out_dir = Path(out_dir) if out_dir else OUTPUT_DIR
        self.out_dir.mkdir(parents=True, exist_ok=True)

        exchange_class = getattr(ccxt, exchange_id)
        self.exchange = exchange_class({"enableRateLimit": True})

    def _fetch_snapshot(self) -> Snapshot | None:
        try:
            order_book: Dict[str, List[List[float]]] = self.exchange.fetch_order_book(
                self.symbol, limit=self.depth_levels
            )
        except Exception:
            return None

        bids = order_book.get("bids", [])
        asks = order_book.get("asks", [])
        if not bids or not asks:
            return None

        best_bid_price, best_bid_size = bids[0][0], bids[0][1]
        best_ask_price, best_ask_size = asks[0][0], asks[0][1]
        mid_price = (best_bid_price + best_ask_price) / 2.0
        spread_abs = max(best_ask_price - best_bid_price, 0.0)

        depth_bid_sum = sum(level[1] for level in bids[: self.depth_levels])
        depth_ask_sum = sum(level[1] for level in asks[: self.depth_levels])

        ts_ms = int(time.time() * 1000)

        return Snapshot(
            timestamp_ms=ts_ms,
            bid_price=float(best_bid_price),
            bid_size=float(best_bid_size),
            ask_price=float(best_ask_price),
            ask_size=float(best_ask_size),
            mid_price=float(mid_price),
            spread_abs=float(spread_abs),
            depth_bid_sum=float(depth_bid_sum),
            depth_ask_sum=float(depth_ask_sum),
        )

    def collect(self, duration_s: float, fetch_interval_s: float) -> pd.DataFrame:
        end_time = time.time() + duration_s
        rows: List[Dict[str, float]] = []

        while time.time() < end_time:
            snap = self._fetch_snapshot()
            if snap is not None:
                rows.append(snap.__dict__)
            time.sleep(max(fetch_interval_s, 0.0))

        df = pd.DataFrame(rows)
        return df

    def save(self, df: pd.DataFrame) -> Path:
        if df.empty:
            raise ValueError("No snapshots collected; dataframe is empty.")
        ts = int(df["timestamp_ms"].iloc[0])
        basename = f"snapshots_{self.symbol.replace('/', '')}_{ts}"
        parquet_path = self.out_dir / f"{basename}.parquet"
        json_path = self.out_dir / f"{basename}.json"

        df.to_parquet(parquet_path, index=False)
        df.to_json(json_path, orient="records", lines=True)
        return parquet_path
