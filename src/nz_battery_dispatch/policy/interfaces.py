from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class DispatchPolicy(ABC):
    @abstractmethod
    def decide(self, row: pd.Series, state: dict) -> dict:
        ...
