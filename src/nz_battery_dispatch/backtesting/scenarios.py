from __future__ import annotations

import pandas as pd


def label_operational_scenarios(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["extreme_spike_window"] = (out["price"] >= out["price"].quantile(0.98)).astype(int)
    out["winter_peak_window"] = ((out["month"].isin([6, 7, 8])) & (out["hour"].isin([17, 18, 19, 20]))).astype(int)
    out["latency_scenario"] = out["latency_flag"].astype(int)
    out["partial_availability_scenario"] = (out["availability_factor"] < 0.8).astype(int)
    return out


def scenario_summary(backtest_df: pd.DataFrame, original_df: pd.DataFrame) -> dict:
    merged = backtest_df.merge(
        original_df[["timestamp", "month", "hour", "latency_flag", "availability_factor"]],
        on="timestamp",
        how="left",
    )
    merged = label_operational_scenarios(merged)
    metrics = {}
    for col in ["extreme_spike_window", "winter_peak_window", "latency_scenario", "partial_availability_scenario"]:
        subset = merged[merged[col] == 1]
        if len(subset) == 0:
            metrics[col] = {"rows": 0, "net_revenue": 0.0, "avg_confidence": 0.0}
        else:
            metrics[col] = {
                "rows": int(len(subset)),
                "net_revenue": float(subset["net_revenue"].sum()),
                "avg_confidence": float(subset["confidence"].mean()),
                "fallback_rate": float(subset["fallback_used"].mean()),
            }
    return metrics
