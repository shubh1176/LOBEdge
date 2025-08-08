from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class SimResults:
    trades: pd.DataFrame
    equity_curve: pd.Series
    metrics: Dict[str, float]


def run_execution_simulator(
    df: pd.DataFrame,
    y_pred: pd.Series,
    k_ahead: int,
    slippage_bps: float = 1.5,
    fee_bps: float = 1.0,
    exit_price_mode: str = "mid",  # "mid" or "quote"
) -> SimResults:
    if df.empty:
        raise ValueError("Input dataframe is empty")

    slip = slippage_bps * 1e-4
    fee = fee_bps * 1e-4

    n = min(len(df), len(y_pred)) - k_ahead
    if n <= 0:
        raise ValueError("Not enough data after considering k_ahead")

    side_raw = y_pred.iloc[:n].copy()
    trade_mask = side_raw.notna().to_numpy()
    if trade_mask.sum() == 0:
        empty_trades = pd.DataFrame(
            columns=["timestamp_ms", "side", "entry_bid", "entry_ask", "exit_mid", "pnl"]
        )
        return SimResults(trades=empty_trades, equity_curve=pd.Series(dtype=float), metrics={
            "num_trades": 0.0,
            "hit_rate": 0.0,
            "avg_pnl": 0.0,
            "std_pnl": 0.0,
            "sharpe_per_trade": 0.0,
            "total_pnl": 0.0,
        })
    side01 = side_raw.fillna(0).astype(int).to_numpy()[trade_mask]
    side_signed = np.where(side01 == 1, 1, -1)

    bid = df["bid_price"].iloc[:n].to_numpy()[trade_mask]
    ask = df["ask_price"].iloc[:n].to_numpy()[trade_mask]
    mid_next = df["mid_price"].shift(-k_ahead).iloc[:n].to_numpy()[trade_mask]
    bid_next = df["bid_price"].shift(-k_ahead).iloc[:n].to_numpy()[trade_mask]
    ask_next = df["ask_price"].shift(-k_ahead).iloc[:n].to_numpy()[trade_mask]

    # Entry and exit prices with conservative slippage and fees
    entry_long = ask * (1 + slip) * (1 + fee)
    if exit_price_mode == "quote":
        exit_long_raw = bid_next
    else:
        exit_long_raw = mid_next
    exit_long = exit_long_raw * (1 - slip) * (1 - fee)
    pnl_long = exit_long - entry_long

    entry_short = bid * (1 - slip) * (1 - fee)
    if exit_price_mode == "quote":
        exit_short_raw = ask_next
    else:
        exit_short_raw = mid_next
    exit_short = exit_short_raw * (1 + slip) * (1 + fee)
    pnl_short = entry_short - exit_short

    pnl = np.where(side_signed > 0, pnl_long, pnl_short)

    trades = pd.DataFrame(
        {
            "timestamp_ms": df["timestamp_ms"].iloc[:n].to_numpy()[trade_mask],
            "side": np.where(side_signed > 0, "LONG", "SHORT"),
            "entry_bid": bid,
            "entry_ask": ask,
            "exit_price": np.where(side_signed > 0, exit_long_raw, exit_short_raw),
            "pnl": pnl,
        }
    )

    equity_curve = trades["pnl"].cumsum()

    hit_rate = float((trades["pnl"] > 0).mean()) if len(trades) else 0.0
    avg_pnl = float(trades["pnl"].mean()) if len(trades) else 0.0
    std_pnl = float(trades["pnl"].std(ddof=1)) if len(trades) > 1 else 0.0
    sharpe = float(avg_pnl / std_pnl) if std_pnl > 0 else 0.0

    metrics = {
        "num_trades": float(len(trades)),
        "hit_rate": hit_rate,
        "avg_pnl": avg_pnl,
        "std_pnl": std_pnl,
        "sharpe_per_trade": sharpe,
        "total_pnl": float(trades["pnl"].sum()),
    }

    return SimResults(trades=trades, equity_curve=equity_curve, metrics=metrics)


def run_edge_based_simulator(
    df: pd.DataFrame,
    y_pred_bps: pd.Series,
    k_ahead: int,
    slippage_bps: float = 1.5,
    fee_bps: float = 1.0,
    margin_bps: float = 0.0,
    allow_long: bool = True,
    allow_short: bool = True,
    max_spread_bps: Optional[float] = None,
    exit_price_mode: str = "mid",
) -> SimResults:
    if df.empty:
        raise ValueError("Input dataframe is empty")

    cost_bps = (df["spread_bps"] / 2.0).fillna(0) + slippage_bps + fee_bps
    edge = y_pred_bps.copy()

    # Spread filter
    if max_spread_bps is not None:
        spread_ok = (df["spread_bps"] <= max_spread_bps)
    else:
        spread_ok = pd.Series(True, index=df.index)

    # Trade conditions (always consider both sides)
    go_long = (edge >= (cost_bps + margin_bps)) & spread_ok & True
    go_short = (edge <= -(cost_bps + margin_bps)) & spread_ok & True

    side = pd.Series(index=df.index, dtype=float)
    side[go_long] = 1.0
    side[go_short] = -1.0

    # Reuse execution logic by mapping to 0/1 style
    y01 = side.map({1.0: 1, -1.0: 0})
    results = run_execution_simulator(
        df=df,
        y_pred=y01,
        k_ahead=k_ahead,
        slippage_bps=slippage_bps,
        fee_bps=fee_bps,
        exit_price_mode=exit_price_mode,
    )
    # Attach predicted edge for downstream plotting if lengths align
    try:
        mask = y01.notna().iloc[: len(df) - k_ahead].to_numpy()
        pred_edge = y_pred_bps.iloc[: len(df) - k_ahead].to_numpy()[mask]
        if len(pred_edge) == len(results.trades):
            results.trades["pred_edge_bps"] = pred_edge
            # Also attach spread and cost used at decision time
            spread_used = df["spread_bps"].iloc[: len(df) - k_ahead].to_numpy()[mask]
            cost_used = cost_bps.iloc[: len(df) - k_ahead].to_numpy()[mask]
            results.trades["spread_bps"] = spread_used
            results.trades["cost_bps"] = cost_used
            # Compute pnl in bps relative to entry price
            entry_price = np.where(results.trades["side"] == "LONG", results.trades["entry_ask"], results.trades["entry_bid"])  # type: ignore
            results.trades["pnl_bps"] = results.trades["pnl"].to_numpy() / entry_price * 1e4
    except Exception:
        pass
    return results
