from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover
    lgb = None


@dataclass
class TrainResults:
    model_path: Path
    accuracy_train: float
    accuracy_test: float
    report_test: str


def time_series_train_test_split(
    X: pd.DataFrame, y: pd.Series, test_fraction: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    n = len(X)
    split_index = int(n * (1 - test_fraction))
    return X.iloc[:split_index], X.iloc[split_index:], y.iloc[:split_index], y.iloc[split_index:]


def train_logistic_baseline(
    X: pd.DataFrame, y: pd.Series, out_dir: Path, model_name: str = "logistic_baseline.joblib"
) -> TrainResults:
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = time_series_train_test_split(X, y, test_fraction=0.2)
    pipeline.fit(X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    acc_train = float(accuracy_score(y_train, y_pred_train))
    acc_test = float(accuracy_score(y_test, y_pred_test))
    report = classification_report(y_test, y_pred_test)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / model_name
    joblib.dump(pipeline, model_path)

    return TrainResults(
        model_path=model_path,
        accuracy_train=acc_train,
        accuracy_test=acc_test,
        report_test=report,
    )


def load_model(model_path: Path):
    return joblib.load(model_path)


# ---------------------- Cost-aware regression models ----------------------

@dataclass
class RegressionResults:
    model_path: Path
    train_mae: float
    test_mae: float


def train_huber_regression(
    X: pd.DataFrame,
    y_bps: pd.Series,
    out_dir: Path,
    model_name: str = "huber_edge_reg.joblib",
) -> RegressionResults:
    # Robust regression on future move in bps
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("reg", HuberRegressor(max_iter=2000, epsilon=1.35)),
        ]
    )

    X_train, X_test, y_train, y_test = time_series_train_test_split(X, y_bps, test_fraction=0.2)
    pipeline.fit(X_train, y_train)

    from sklearn.metrics import mean_absolute_error

    mae_train = float(mean_absolute_error(y_train, pipeline.predict(X_train)))
    mae_test = float(mean_absolute_error(y_test, pipeline.predict(X_test)))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / model_name
    joblib.dump(pipeline, model_path)

    return RegressionResults(model_path=model_path, train_mae=mae_train, test_mae=mae_test)


def train_lightgbm_regression(
    X: pd.DataFrame,
    y_bps: pd.Series,
    out_dir: Path,
    model_name: str = "lgb_edge_reg.joblib",
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    n_estimators: int = 400,
) -> Optional[RegressionResults]:
    if lgb is None:
        return None
    X_train, X_test, y_train, y_test = time_series_train_test_split(X, y_bps, test_fraction=0.2)

    model = lgb.LGBMRegressor(
        objective="huber",
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], eval_metric="l1", verbose=False)

    from sklearn.metrics import mean_absolute_error

    mae_train = float(mean_absolute_error(y_train, model.predict(X_train)))
    mae_test = float(mean_absolute_error(y_test, model.predict(X_test)))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / model_name
    joblib.dump(model, model_path)

    return RegressionResults(model_path=model_path, train_mae=mae_train, test_mae=mae_test)
