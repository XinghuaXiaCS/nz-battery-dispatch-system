from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import pandas as pd


class QuantileForecastModel(ABC):
    @abstractmethod
    def fit(self, df: pd.DataFrame, feature_cols: Iterable[str], target_col: str) -> None:
        ...

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        ...
