"""Backend-agnostic loader for the trained forecaster."""

from __future__ import annotations

from pathlib import Path

from nz_battery_dispatch.forecasting.interfaces import QuantileForecastModel
from nz_battery_dispatch.forecasting.model import QuantileGBRForecaster


def load_forecaster(model_dir: str | Path, region: str, backend: str = "gbr") -> QuantileForecastModel:
    model_dir = Path(model_dir)
    backend = (backend or "gbr").lower()
    if backend == "tft":
        from nz_battery_dispatch.forecasting.tft import TFTForecaster

        path = model_dir / f"{region}_tft.pt"
        return TFTForecaster.load(str(path))
    path = model_dir / f"{region}_forecast.joblib"
    return QuantileGBRForecaster.load(str(path))
