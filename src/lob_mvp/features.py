from __future__ import annotations

import pandas as pd


def add_microstructure_features(df: pd.DataFrame, short_window: int = 20) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()

    # Basic top-of-book derived metrics
    out["spread_bps"] = (out["spread_abs"] / out["mid_price"]).clip(lower=0) * 1e4
    out["imbalance"] = (out["bid_size"] - out["ask_size"]) / (
        (out["bid_size"] + out["ask_size"]).replace(0, pd.NA)
    )
    out["imbalance"] = out["imbalance"].fillna(0.0)

    out["depth_imbalance"] = (out["depth_bid_sum"] - out["depth_ask_sum"]) / (
        (out["depth_bid_sum"] + out["depth_ask_sum"]).replace(0, pd.NA)
    )
    out["depth_imbalance"] = out["depth_imbalance"].fillna(0.0)

    # Microprice and deviation
    out["microprice"] = (
        out["bid_price"] * out["ask_size"] + out["ask_price"] * out["bid_size"]
    ) / ((out["bid_size"] + out["ask_size"]).replace(0, pd.NA))
    out["microprice"] = out["microprice"].fillna(out["mid_price"])  # fallback
    out["microprice_dev_bps"] = ((out["microprice"] - out["mid_price"]) / out["mid_price"]) * 1e4

    # Short rolling VWAP-like measure using top-of-book sizes
    top_vwap = (out["bid_price"] * out["bid_size"] + out["ask_price"] * out["ask_size"]) / (
        (out["bid_size"] + out["ask_size"]).replace(0, pd.NA)
    )
    top_vwap = top_vwap.fillna(out["mid_price"])  # fallback

    out["short_vwap"] = top_vwap.rolling(window=short_window, min_periods=1).mean()
    out["short_vwap_dev_bps"] = ((out["short_vwap"] - out["mid_price"]) / out["mid_price"]) * 1e4

    # Depth pressure ratio
    denom = (out["depth_bid_sum"] + out["depth_ask_sum"]).replace(0, pd.NA)
    out["depth_pressure"] = (out["depth_bid_sum"] - out["depth_ask_sum"]) / denom
    out["depth_pressure"] = out["depth_pressure"].fillna(0.0)

    # Simple returns and deltas
    out["mid_return_bps"] = out["mid_price"].pct_change().fillna(0.0) * 1e4
    out["d_imbalance_1"] = out["imbalance"].diff().fillna(0.0)
    out["d_imbalance_5"] = out["imbalance"].diff(5).fillna(0.0)
    out["d_depth_imbalance_1"] = out["depth_imbalance"].diff().fillna(0.0)
    out["d_depth_imbalance_5"] = out["depth_imbalance"].diff(5).fillna(0.0)
    out["d_spread_bps_1"] = out["spread_bps"].diff().fillna(0.0)
    out["d_spread_bps_5"] = out["spread_bps"].diff(5).fillna(0.0)
    out["d_microprice_dev_bps_1"] = out["microprice_dev_bps"].diff().fillna(0.0)
    out["d_microprice_dev_bps_5"] = out["microprice_dev_bps"].diff(5).fillna(0.0)
    out["d_depth_pressure_1"] = out["depth_pressure"].diff().fillna(0.0)
    out["d_depth_pressure_5"] = out["depth_pressure"].diff(5).fillna(0.0)

    return out


def select_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        # levels/static
        "spread_bps",
        "imbalance",
        "depth_imbalance",
        "short_vwap_dev_bps",
        "microprice_dev_bps",
        "mid_return_bps",
        "depth_bid_sum",
        "depth_ask_sum",
        "depth_pressure",
        # deltas/changes
        "d_imbalance_1",
        "d_imbalance_5",
        "d_depth_imbalance_1",
        "d_depth_imbalance_5",
        "d_spread_bps_1",
        "d_spread_bps_5",
        "d_microprice_dev_bps_1",
        "d_microprice_dev_bps_5",
        "d_depth_pressure_1",
        "d_depth_pressure_5",
    ]
    return df[feature_cols].copy()
