from __future__ import annotations

import numpy as np
import pandas as pd


def make_next_k_move_labels(
    df: pd.DataFrame,
    k_ahead: int,
    eps_bps: float = 0.5,
    neutral_as_nan: bool = True,
) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)

    future_mid = df["mid_price"].shift(-k_ahead)
    rel_move_bps = (future_mid - df["mid_price"]) / df["mid_price"] * 1e4

    if neutral_as_nan:
        y = pd.Series(index=rel_move_bps.index, dtype=float)
        y[rel_move_bps > eps_bps] = 1.0
        y[rel_move_bps < -eps_bps] = 0.0
        # values within [-eps, eps] remain NaN (neutral)
    else:
        y = (rel_move_bps > 0).astype(float)

    # The last k_ahead rows have NaN future_mid; keep NaN to be dropped later
    return y


def future_move_bps(
    df: pd.DataFrame,
    k_ahead: int,
) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    future_mid = df["mid_price"].shift(-k_ahead)
    rel_move_bps = (future_mid - df["mid_price"]) / df["mid_price"] * 1e4
    return rel_move_bps


def align_features_and_labels(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    n = min(len(X), len(y))
    Xn = X.iloc[:n].copy()
    yn = y.iloc[:n].copy()
    mask = yn.notna()
    Xn = Xn.loc[mask].reset_index(drop=True)
    yn = yn.loc[mask].astype(int).reset_index(drop=True)
    return Xn, yn
