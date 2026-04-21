from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    raw: dict[str, Any]

    def __getitem__(self, item: str) -> Any:
        return self.raw[item]

    @property
    def paths(self) -> dict[str, Any]:
        return self.raw["paths"]

    @property
    def battery(self) -> dict[str, Any]:
        return self.raw["battery"]

    @property
    def forecast(self) -> dict[str, Any]:
        return self.raw["forecast"]

    @property
    def policy(self) -> dict[str, Any]:
        return self.raw["policy"]

    @property
    def monitoring(self) -> dict[str, Any]:
        return self.raw["monitoring"]


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    return Config(payload)
