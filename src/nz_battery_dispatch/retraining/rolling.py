"""Rolling-origin retraining loop.

Runs walk-forward retraining across time. For each fold:
  1. Train on data up to the fold cutoff.
  2. Score the next `step_days` as the test slice.
  3. Compute forecast metrics + drift vs the training slice.
  4. Record whether a retrain would be triggered under the monitoring rules.

This is the orchestration layer that turns the one-shot trigger in
`monitoring.reporting._retrain_flag` into a repeatable longitudinal process.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pandas as pd

from nz_battery_dispatch.forecasting.metrics import summarise_forecast_metrics
from nz_battery_dispatch.forecasting.model import QuantileGBRConfig, QuantileGBRForecaster
from nz_battery_dispatch.monitoring.drift import population_stability_index


@dataclass
class RollingFold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def _build_folds(
    df: pd.DataFrame,
    initial_train_days: int,
    step_days: int,
    max_folds: int,
) -> list[RollingFold]:
    df = df.sort_values("timestamp").reset_index(drop=True)
    start = df["timestamp"].min()
    end = df["timestamp"].max()
    folds: list[RollingFold] = []
    cutoff = start + timedelta(days=initial_train_days)
    fold_idx = 0
    while cutoff + timedelta(days=step_days) <= end and fold_idx < max_folds:
        test_end = cutoff + timedelta(days=step_days)
        folds.append(
            RollingFold(
                fold=fold_idx,
                train_start=start,
                train_end=cutoff,
                test_start=cutoff,
                test_end=test_end,
            )
        )
        cutoff = test_end
        fold_idx += 1
    return folds


def rolling_retrain(
    df: pd.DataFrame,
    forecast_cfg: dict,
    monitoring_cfg: dict,
    initial_train_days: int = 60,
    step_days: int = 14,
    max_folds: int = 8,
) -> pd.DataFrame:
    """Walk forward through `df`, refitting at each fold and recording metrics.

    Returns a dataframe with one row per fold, including a ``retrain_triggered``
    flag derived from the same rules used in the live monitoring pipeline.
    """
    feature_cols = forecast_cfg["features"]
    target_col = "target_price_t_plus_1"
    folds = _build_folds(df, initial_train_days, step_days, max_folds)
    records: list[dict[str, Any]] = []

    for fold in folds:
        train = df[(df["timestamp"] >= fold.train_start) & (df["timestamp"] < fold.train_end)]
        test = df[(df["timestamp"] >= fold.test_start) & (df["timestamp"] < fold.test_end)]
        train = train.dropna(subset=feature_cols + [target_col])
        test = test.dropna(subset=feature_cols + [target_col])
        if train.empty or test.empty:
            continue

        model = QuantileGBRForecaster(QuantileGBRConfig(**forecast_cfg["model"]))
        model.fit(train, feature_cols=feature_cols, target_col=target_col)
        scored = model.predict(test)
        forecast_metrics = summarise_forecast_metrics(scored, target_col)

        psi_values = [
            population_stability_index(train[col], test[col], bins=monitoring_cfg["psi_bins"])
            for col in feature_cols
        ]
        max_psi = max(psi_values) if psi_values else 0.0

        rules = monitoring_cfg["retrain"]
        retrain = (
            forecast_metrics["interval_coverage"] < rules["interval_coverage_floor"]
            or max_psi > rules["feature_psi_threshold"]
        )

        records.append(
            {
                "fold": fold.fold,
                "train_end": str(fold.train_end),
                "test_end": str(fold.test_end),
                "mae": forecast_metrics["mae"],
                "rmse": forecast_metrics["rmse"],
                "interval_coverage": forecast_metrics["interval_coverage"],
                "max_feature_psi": max_psi,
                "retrain_triggered": retrain,
            }
        )

    return pd.DataFrame(records)
