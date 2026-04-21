from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nz_battery_dispatch.utils.logging_utils import get_logger

LOGGER = get_logger(__name__)


REGION_OFFSETS = {"UNI": 6.0, "CNI": 12.0, "LNI": 8.0, "USI": 4.0, "LSI": 2.0}


def _price_formula(hour: int, dow: int, region: str, load: float, generation: float, reserve: float,
                   temperature: float, hydro_index: float, outage_index: float, shock: float) -> float:
    evening_peak = 18 <= hour <= 21
    morning_peak = 7 <= hour <= 9
    peak_component = 26 if evening_peak else 10 if morning_peak else -4
    weekend_adj = -5 if dow in {5, 6} else 0
    renewable_balance = -0.08 * generation + 0.09 * load
    weather_stress = max(0, 16 - temperature) * 1.2 + max(0, temperature - 27) * 0.8
    scarcity = 22 * outage_index + 12 * (1 - hydro_index)
    return max(
        20.0,
        65
        + REGION_OFFSETS[region]
        + peak_component
        + weekend_adj
        + renewable_balance
        + 0.45 * reserve
        + weather_stress
        + scarcity
        + shock,
    )


def bootstrap_sample_data(raw_dir: str | Path, start: str, end: str, regions: list[str], seed: int = 42) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(start=start, end=end, freq="h")
    records: list[dict] = []

    for region in regions:
        for ts in timestamps:
            hour = ts.hour
            dow = ts.dayofweek
            month = ts.month
            is_winter = month in {6, 7, 8}
            base_temp = 19 - 6 * np.cos((hour / 24) * 2 * np.pi)
            seasonal_temp = -5 if is_winter else 3
            temperature = base_temp + seasonal_temp + rng.normal(0, 1.2)
            wind_speed = max(0.5, 7 + 3 * np.sin((hour / 24) * 2 * np.pi) + rng.normal(0, 1.1))
            load = 720 + 80 * (1 if 18 <= hour <= 21 else 0) + 45 * (1 if 7 <= hour <= 9 else 0)
            load += 25 * (1 if is_winter else -0.3) + REGION_OFFSETS[region] * 6 + rng.normal(0, 20)
            generation = 660 + 45 * np.cos((hour / 24) * 2 * np.pi) + rng.normal(0, 18)
            generation += 12 * wind_speed + (15 if region in {"LSI", "USI"} else 0)
            hydro_index = float(np.clip(0.55 + 0.25 * np.sin((month / 12) * 2 * np.pi) + rng.normal(0, 0.08), 0.1, 1.0))
            outage_index = float(np.clip(rng.normal(0.08, 0.05), 0.0, 0.5))
            reserve_price = max(5.0, 18 + 10 * (1 if 17 <= hour <= 21 else 0) + 12 * outage_index + rng.normal(0, 4.0))
            shock = rng.normal(0, 6.0)
            if rng.uniform() < 0.008:
                shock += rng.uniform(80, 180)
            price = _price_formula(hour, dow, region, load, generation, reserve_price, temperature, hydro_index, outage_index, shock)

            transmission_limit = 150 + (15 if region == "CNI" else 0) + rng.normal(0, 5.0)
            availability_factor = float(np.clip(0.98 - outage_index * 0.3 + rng.normal(0, 0.01), 0.5, 1.0))
            latency_flag = int(rng.uniform() < 0.01)

            records.append(
                {
                    "timestamp": ts,
                    "region": region,
                    "price": round(price, 4),
                    "load_mw": round(float(load), 4),
                    "generation_mw": round(float(generation), 4),
                    "hydro_index": round(hydro_index, 4),
                    "outage_index": round(outage_index, 4),
                    "reserve_price": round(float(reserve_price), 4),
                    "temperature_c": round(float(temperature), 4),
                    "wind_speed": round(float(wind_speed), 4),
                    "transmission_limit_mw": round(float(transmission_limit), 4),
                    "availability_factor": round(float(availability_factor), 4),
                    "latency_flag": latency_flag,
                }
            )

    df = pd.DataFrame(records)

    df[["timestamp", "region", "price"]].to_csv(raw_dir / "market_prices.csv", index=False)
    df[["timestamp", "region", "load_mw"]].to_csv(raw_dir / "load.csv", index=False)
    df[["timestamp", "region", "generation_mw", "hydro_index", "outage_index"]].to_csv(raw_dir / "generation.csv", index=False)
    df[["timestamp", "region", "reserve_price"]].to_csv(raw_dir / "reserve.csv", index=False)
    df[["timestamp", "region", "temperature_c", "wind_speed"]].to_csv(raw_dir / "weather.csv", index=False)
    df[["timestamp", "region", "transmission_limit_mw", "availability_factor", "latency_flag"]].to_csv(raw_dir / "constraints.csv", index=False)

    LOGGER.info("Sample data written to %s", raw_dir)
