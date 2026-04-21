from __future__ import annotations

from pathlib import Path

import pandas as pd

from nz_battery_dispatch.forecasting.interfaces import QuantileForecastModel
from nz_battery_dispatch.forecasting.metrics import summarise_forecast_metrics
from nz_battery_dispatch.forecasting.model import QuantileGBRConfig, QuantileGBRForecaster
from nz_battery_dispatch.tracking import log_file, log_metrics, log_params_flat, start_run
from nz_battery_dispatch.utils.logging_utils import get_logger

LOGGER = get_logger(__name__)


def temporal_split(df: pd.DataFrame, train_fraction: float, val_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + val_fraction))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def _build_forecaster(forecast_cfg: dict) -> tuple[QuantileForecastModel, str]:
    """Pick the forecaster backend from config.

    forecast.backend ∈ {"gbr", "tft"} — defaults to "gbr" for speed.
    """
    backend = forecast_cfg.get("backend", "gbr").lower()
    if backend == "tft":
        from nz_battery_dispatch.forecasting.tft import TFTConfig, TFTForecaster

        tft_cfg = TFTConfig(**forecast_cfg.get("tft", {}))
        return TFTForecaster(tft_cfg), "tft"
    gbr_cfg = QuantileGBRConfig(**forecast_cfg.get("model", {}))
    return QuantileGBRForecaster(gbr_cfg), "gbr"


def train_forecast_model(config: dict, df: pd.DataFrame) -> tuple[str, dict]:
    forecast_cfg = config["forecast"]
    model, backend = _build_forecaster(forecast_cfg)
    feature_cols = forecast_cfg["features"]
    target_col = "target_price_t_plus_1"

    train_df, val_df, test_df = temporal_split(
        df,
        train_fraction=config["data"]["train_fraction"],
        val_fraction=config["data"]["val_fraction"],
    )

    model.fit(train_df, feature_cols=feature_cols, target_col=target_col)

    scored_val = model.predict(val_df.dropna(subset=feature_cols + [target_col]))
    scored_test = model.predict(test_df.dropna(subset=feature_cols + [target_col]))

    # TFT returns NaNs for the first `encoder_len` rows; drop them before metrics.
    scored_val = scored_val.dropna(subset=["pred_p50"])
    scored_test = scored_test.dropna(subset=["pred_p50"])

    metrics = {
        "validation": summarise_forecast_metrics(scored_val, target_col),
        "test": summarise_forecast_metrics(scored_test, target_col),
    }

    model_dir = Path(config["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    suffix = "tft.pt" if backend == "tft" else "forecast.joblib"
    model_path = model_dir / f"{config['data']['default_region']}_{suffix}"
    model.save(str(model_path))

    LOGGER.info("Saved %s forecast model to %s", backend, model_path)

    # ---- MLflow tracking ---- #
    with start_run(
        experiment="nz-battery-dispatch-forecast",
        run_name=f"{config['data']['default_region']}_{backend}",
        tags={"backend": backend, "region": config["data"]["default_region"]},
    ):
        log_params_flat(forecast_cfg, prefix="forecast")
        log_params_flat({"train_fraction": config["data"]["train_fraction"],
                         "val_fraction": config["data"]["val_fraction"]}, prefix="data")
        log_metrics(metrics["validation"], prefix="val")
        log_metrics(metrics["test"], prefix="test")
        log_file(str(model_path))

    return str(model_path), metrics
