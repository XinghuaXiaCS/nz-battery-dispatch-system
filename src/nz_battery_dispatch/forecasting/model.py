from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from nz_battery_dispatch.forecasting.interfaces import QuantileForecastModel


@dataclass
class QuantileGBRConfig:
    learning_rate: float = 0.05
    max_depth: int = 3
    n_estimators: int = 250
    min_samples_leaf: int = 20


class QuantileGBRForecaster(QuantileForecastModel):
    def __init__(self, config: QuantileGBRConfig):
        self.config = config
        self.models: dict[float, GradientBoostingRegressor] = {}
        self.feature_cols: list[str] = []
        self.target_col: str = ""

    def fit(self, df: pd.DataFrame, feature_cols: Iterable[str], target_col: str) -> None:
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        train_df = df.dropna(subset=self.feature_cols + [target_col]).copy()

        for quantile in [0.1, 0.5, 0.9]:
            # All three quantiles use the pinball (quantile) loss.
            # Using squared_error for p50 would fit the conditional MEAN rather
            # than the median and can produce quantile crossings (p50 > p90) on
            # right-skewed electricity prices.
            model = GradientBoostingRegressor(
                loss="quantile",
                alpha=quantile,
                learning_rate=self.config.learning_rate,
                max_depth=self.config.max_depth,
                n_estimators=self.config.n_estimators,
                min_samples_leaf=self.config.min_samples_leaf,
                random_state=42,
            )
            model.fit(train_df[self.feature_cols], train_df[target_col])
            self.models[quantile] = model

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        scoring = df.copy()
        x = scoring[self.feature_cols]
        p10 = self.models[0.1].predict(x)
        p50 = self.models[0.5].predict(x)
        p90 = self.models[0.9].predict(x)
        # Enforce monotonic quantiles row-wise to eliminate crossings.
        stacked = np.sort(np.vstack([p10, p50, p90]).T, axis=1)
        scoring["pred_p10"] = stacked[:, 0]
        scoring["pred_p50"] = stacked[:, 1]
        scoring["pred_p90"] = stacked[:, 2]
        scoring["interval_width"] = scoring["pred_p90"] - scoring["pred_p10"]
        return scoring

    def feature_importance(self) -> pd.DataFrame:
        """Per-quantile feature importances for interpretability / driver analysis."""
        rows = []
        for quantile, model in self.models.items():
            for feature, importance in zip(self.feature_cols, model.feature_importances_):
                rows.append({"quantile": quantile, "feature": feature, "importance": float(importance)})
        imp = pd.DataFrame(rows)
        imp["importance_rank"] = (
            imp.groupby("quantile")["importance"].rank(method="dense", ascending=False).astype(int)
        )
        return imp.sort_values(["quantile", "importance"], ascending=[True, False]).reset_index(drop=True)

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "config": self.config,
                "feature_cols": self.feature_cols,
                "target_col": self.target_col,
                "models": self.models,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "QuantileGBRForecaster":
        payload = joblib.load(path)
        obj = cls(payload["config"])
        obj.feature_cols = payload["feature_cols"]
        obj.target_col = payload["target_col"]
        obj.models = payload["models"]
        return obj


def point_forecast_from_quantiles(pred_df: pd.DataFrame) -> np.ndarray:
    return pred_df["pred_p50"].to_numpy()
