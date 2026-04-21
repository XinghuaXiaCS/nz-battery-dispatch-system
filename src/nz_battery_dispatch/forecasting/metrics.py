from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1.0, denom)
    return float(np.mean(2 * np.abs(y_true - y_pred) / denom))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    delta = y_true - y_pred
    return float(np.mean(np.maximum(quantile * delta, (quantile - 1) * delta)))


def interval_coverage(y_true: np.ndarray, p10: np.ndarray, p90: np.ndarray) -> float:
    mask = (y_true >= p10) & (y_true <= p90)
    return float(np.mean(mask))


def summarise_forecast_metrics(df: pd.DataFrame, target_col: str) -> dict[str, float]:
    y = df[target_col].to_numpy()
    p50 = df["pred_p50"].to_numpy()
    out = {
        "mae": mae(y, p50),
        "rmse": rmse(y, p50),
        "smape": smape(y, p50),
        "pinball_p10": pinball_loss(y, df["pred_p10"].to_numpy(), 0.1),
        "pinball_p50": pinball_loss(y, p50, 0.5),
        "pinball_p90": pinball_loss(y, df["pred_p90"].to_numpy(), 0.9),
        "interval_coverage": interval_coverage(y, df["pred_p10"].to_numpy(), df["pred_p90"].to_numpy()),
    }
    return out
