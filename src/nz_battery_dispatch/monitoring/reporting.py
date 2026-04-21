from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nz_battery_dispatch.forecasting.metrics import summarise_forecast_metrics
from nz_battery_dispatch.monitoring.drift import ks_like_statistic, population_stability_index


def build_monitoring_report(train_df: pd.DataFrame, scored_test_df: pd.DataFrame, backtest_df: pd.DataFrame,
                            config: dict) -> dict:
    feature_cols = config["forecast"]["features"]

    drift = {}
    for col in feature_cols:
        drift[col] = {
            "psi": population_stability_index(train_df[col], scored_test_df[col], bins=config["monitoring"]["psi_bins"]),
            "ks_like": ks_like_statistic(train_df[col], scored_test_df[col]),
        }

    report = {
        "forecast_metrics": summarise_forecast_metrics(scored_test_df, "target_price_t_plus_1"),
        "policy_metrics": {
            "realised_pnl": float(backtest_df["net_revenue"].sum()),
            "avg_confidence": float(backtest_df["confidence"].mean()),
            "fallback_rate": float(backtest_df["fallback_used"].mean()),
            "guardrail_violations": int(backtest_df["reason_codes"].str.contains("SOC_GUARDRAIL_OVERRIDE").sum()),
            "action_distribution": backtest_df["action"].value_counts(normalize=True).to_dict(),
        },
        "data_drift": drift,
        "retrain_recommended": _retrain_flag(
            forecast_metrics=summarise_forecast_metrics(scored_test_df, "target_price_t_plus_1"),
            drift=drift,
            cfg=config["monitoring"]["retrain"],
        ),
    }
    return report


def _retrain_flag(forecast_metrics: dict, drift: dict, cfg: dict) -> bool:
    if forecast_metrics["interval_coverage"] < cfg["interval_coverage_floor"]:
        return True
    if max(v["psi"] for v in drift.values()) > cfg["feature_psi_threshold"]:
        return True
    return False


def save_monitoring_report(report: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "monitoring_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
