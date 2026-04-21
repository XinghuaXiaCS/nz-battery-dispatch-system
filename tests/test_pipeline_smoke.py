from pathlib import Path

from nz_battery_dispatch.data.sample_data import bootstrap_sample_data
from nz_battery_dispatch.data.warehouse import build_warehouse, read_feature_mart
from nz_battery_dispatch.forecasting.train import train_forecast_model


def test_pipeline_smoke(tmp_path):
    cfg = {
        "project": {"seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "warehouse_dir": str(tmp_path / "warehouse"),
            "warehouse_path": str(tmp_path / "warehouse" / "test.duckdb"),
            "output_dir": str(tmp_path / "outputs"),
            "model_dir": str(tmp_path / "models"),
            "artifact_dir": str(tmp_path / "artifacts"),
        },
        "data": {
            "regions": ["CNI"],
            "start_date": "2024-01-01",
            "end_date": "2024-02-15",
            "train_fraction": 0.70,
            "val_fraction": 0.15,
            "default_region": "CNI",
        },
        "forecast": {
            "features": [
                "lag_1", "lag_2", "lag_24", "roll_mean_24", "roll_std_24", "spread_24",
                "hour", "dow", "month", "is_weekend", "load_mw", "generation_mw",
                "reserve_price", "temperature_c", "wind_speed", "hydro_index", "outage_index"
            ],
            "model": {
                "learning_rate": 0.05,
                "max_depth": 3,
                "n_estimators": 10,
                "min_samples_leaf": 5,
            },
        },
    }
    bootstrap_sample_data(cfg["paths"]["raw_dir"], cfg["data"]["start_date"], cfg["data"]["end_date"], ["CNI"], 42)
    build_warehouse(cfg)
    df = read_feature_mart(cfg["paths"]["warehouse_path"], "CNI")
    model_path, metrics = train_forecast_model(cfg, df)
    assert Path(model_path).exists()
    assert "validation" in metrics
