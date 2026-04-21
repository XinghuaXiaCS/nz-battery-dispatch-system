from __future__ import annotations

from pathlib import Path

import duckdb
from fastapi import FastAPI, HTTPException

from nz_battery_dispatch.config import load_config
from nz_battery_dispatch.forecasting.model import QuantileGBRForecaster
from nz_battery_dispatch.policy.policy_engine import DispatchPolicyEngine, PolicyState
from nz_battery_dispatch.services.schemas import DecisionResponse

app = FastAPI(title="NZ Battery Dispatch API", version="0.1.0")


def _load_latest_row(config_path: str, region: str):
    cfg = load_config(config_path)
    warehouse_path = cfg.paths["warehouse_path"]
    model_path = Path(cfg.paths["model_dir"]) / f"{region}_forecast.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found for region={region}")

    con = duckdb.connect(warehouse_path, read_only=True)
    row = con.execute(
        "SELECT * FROM inference_view WHERE region = ? ORDER BY timestamp DESC LIMIT 1", [region]
    ).df()
    con.close()
    if row.empty:
        raise HTTPException(status_code=404, detail=f"No inference rows for region={region}")

    model = QuantileGBRForecaster.load(str(model_path))
    scored = model.predict(row)
    return cfg, scored.iloc[0]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/decision/{region}", response_model=DecisionResponse)
def latest_decision(region: str, config_path: str = "configs/base.yaml") -> DecisionResponse:
    cfg, row = _load_latest_row(config_path, region)
    policy = DispatchPolicyEngine(battery_cfg=cfg.battery, policy_cfg=cfg.policy)
    decision = policy.decide(row, PolicyState(soc=cfg.battery["initial_soc"]))

    return DecisionResponse(
        timestamp=str(row["timestamp"]),
        region=region,
        current_price=float(row["price"]),
        forecast={
            "p10": float(row["pred_p10"]),
            "p50": float(row["pred_p50"]),
            "p90": float(row["pred_p90"]),
        },
        decision={
            "action": decision["action"],
            "energy_mw": decision["energy_mw"],
            "reserve_mw": decision["reserve_mw"],
            "risk_level": decision["risk_level"],
            "confidence": decision["confidence"],
            "fallback_used": decision["fallback_used"],
        },
        reason_codes=decision["reason_codes"],
    )
