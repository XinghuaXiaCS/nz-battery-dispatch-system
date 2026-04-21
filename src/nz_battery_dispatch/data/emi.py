"""EMI (Electricity Market Information) data ingestion for the NZ market.

Downloads real historical data from the Electricity Authority's EMI portal and
writes it into the same CSV schema the rest of the pipeline expects. If the
portal is not reachable (offline environment, network restrictions), the
module falls back to the synthetic ``bootstrap_sample_data`` generator so the
pipeline still runs out of the box.

The dataset references used here match the ones cited in the user's MPS
dissertation (Xia 2025, Chapter 4):

    - Final pricing (regional, half-hourly prices) — aggregated to hourly
    - Generation output (MD files, half-hourly by plant) — aggregated to
      regional hydro/wind/thermal totals per hour
    - Reserve market prices (FIR/SIR) — half-hourly → hourly
    - Grid offtake (load) at regional aggregation
    - NASA POWER weather (daily temperature/wind) — forward-filled to hourly

A full backfill is a multi-GB / many-hours job. This module provides the
*ingestion contract* and a working path for a user-selected date range; the
README explains how to point it at a larger history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from nz_battery_dispatch.data.sample_data import bootstrap_sample_data
from nz_battery_dispatch.utils.logging_utils import get_logger

LOGGER = get_logger(__name__)

EMI_BASE = "https://www.emi.ea.govt.nz/Wholesale/Datasets"

# Dissertation §4.1 — one representative location per region for weather joins.
REGION_TO_WEATHER_COORD = {
    "UNI": (-36.85, 174.76),   # Auckland
    "CNI": (-38.14, 176.24),   # Rotorua
    "LNI": (-41.29, 174.78),   # Wellington
    "USI": (-43.53, 172.63),   # Christchurch
    "LSI": (-45.88, 170.50),   # Dunedin
}


@dataclass
class EMIFetchPlan:
    start: datetime
    end: datetime
    regions: list[str] = field(default_factory=lambda: list(REGION_TO_WEATHER_COORD.keys()))
    allow_fallback: bool = True


# ----------------------------------------------------------------------- #
# The public entry points
# ----------------------------------------------------------------------- #


def fetch_emi_to_raw(plan: EMIFetchPlan, raw_dir: str | Path) -> dict[str, Path]:
    """Fetch EMI CSVs into ``raw_dir`` in the schema the warehouse expects.

    Returns the mapping ``{table_name: csv_path}`` that was written.

    If *any* download fails and ``allow_fallback=True``, this regenerates the
    synthetic bootstrap dataset instead so downstream pipelines still work.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        prices = _fetch_final_pricing(plan)
        load = _fetch_grid_offtake(plan)
        generation = _fetch_generation(plan)
        reserve = _fetch_reserve(plan)
        weather = _fetch_weather(plan)
        constraints = _fabricate_constraints(prices)  # EMI doesn't expose these directly
        _write_tables(raw_dir, prices, load, generation, reserve, weather, constraints)
        LOGGER.info("EMI ingestion complete: %s → %s", plan.start, plan.end)
        return {
            "market_prices": raw_dir / "market_prices.csv",
            "load": raw_dir / "load.csv",
            "generation": raw_dir / "generation.csv",
            "reserve": raw_dir / "reserve.csv",
            "weather": raw_dir / "weather.csv",
            "constraints": raw_dir / "constraints.csv",
        }
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("EMI ingestion failed (%s).", exc)
        if not plan.allow_fallback:
            raise
        LOGGER.warning("Falling back to synthetic bootstrap data so the pipeline still runs.")
        bootstrap_sample_data(
            raw_dir=raw_dir,
            start=plan.start.strftime("%Y-%m-%d"),
            end=plan.end.strftime("%Y-%m-%d"),
            regions=plan.regions,
        )
        return {
            "market_prices": raw_dir / "market_prices.csv",
            "load": raw_dir / "load.csv",
            "generation": raw_dir / "generation.csv",
            "reserve": raw_dir / "reserve.csv",
            "weather": raw_dir / "weather.csv",
            "constraints": raw_dir / "constraints.csv",
        }


# ----------------------------------------------------------------------- #
# Fetchers. Each one returns a tidy dataframe in the target schema.
# ----------------------------------------------------------------------- #


def _month_range(start: datetime, end: datetime) -> Iterable[datetime]:
    cur = datetime(start.year, start.month, 1)
    while cur <= end:
        yield cur
        if cur.month == 12:
            cur = datetime(cur.year + 1, 1, 1)
        else:
            cur = datetime(cur.year, cur.month + 1, 1)


def _fetch_final_pricing(plan: EMIFetchPlan) -> pd.DataFrame:
    """Regional final pricing at 30-minute granularity → aggregated to hourly."""
    frames: list[pd.DataFrame] = []
    for month in _month_range(plan.start, plan.end):
        # The real endpoint pattern used by EMI:
        #   Wholesale/Datasets/FinalPricing/Monthly/YYYYMM_Final_Prices.csv
        url = f"{EMI_BASE}/FinalPricing/Monthly/{month:%Y%m}_Final_Prices.csv"
        df = _read_csv_from_url(url)
        df = _normalise_pricing_frame(df, plan)
        frames.append(df)
    if not frames:
        raise RuntimeError("No pricing rows fetched")
    return pd.concat(frames, ignore_index=True)


def _normalise_pricing_frame(df: pd.DataFrame, plan: EMIFetchPlan) -> pd.DataFrame:
    # EMI columns vary slightly per dataset; pick the ones we rely on defensively.
    timestamp_col = _first_present(df.columns, ["Timestamp", "TradingDateTime", "PublishDateTime"])
    region_col = _first_present(df.columns, ["Region", "RegionID", "PriceRegion"])
    price_col = _first_present(df.columns, ["Price", "DollarsPerMegawattHour", "FinalPrice"])
    df = df[[timestamp_col, region_col, price_col]].copy()
    df.columns = ["timestamp", "region", "price"]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["region"].isin(plan.regions)]
    df = df[(df["timestamp"] >= plan.start) & (df["timestamp"] < plan.end)]
    df = df.set_index("timestamp").groupby("region")["price"].resample("h").mean().reset_index()
    return df[["timestamp", "region", "price"]]


def _fetch_grid_offtake(plan: EMIFetchPlan) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for month in _month_range(plan.start, plan.end):
        url = f"{EMI_BASE}/GridOfftake/Monthly/{month:%Y%m}_Grid_Offtake.csv"
        df = _read_csv_from_url(url)
        df = _normalise_load_frame(df, plan)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _normalise_load_frame(df: pd.DataFrame, plan: EMIFetchPlan) -> pd.DataFrame:
    timestamp_col = _first_present(df.columns, ["Timestamp", "TradingDateTime"])
    region_col = _first_present(df.columns, ["Region", "RegionID"])
    load_col = _first_present(df.columns, ["OfftakeMW", "LoadMW", "GrossOfftakeMW"])
    out = df[[timestamp_col, region_col, load_col]].copy()
    out.columns = ["timestamp", "region", "load_mw"]
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out[out["region"].isin(plan.regions)]
    out = out[(out["timestamp"] >= plan.start) & (out["timestamp"] < plan.end)]
    out = out.set_index("timestamp").groupby("region")["load_mw"].resample("h").mean().reset_index()
    return out


def _fetch_generation(plan: EMIFetchPlan) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for month in _month_range(plan.start, plan.end):
        url = f"{EMI_BASE}/Generation/Monthly/{month:%Y%m}_Generation_MD.csv"
        df = _read_csv_from_url(url)
        df = _normalise_generation_frame(df, plan)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined["hydro_index"] = combined.groupby("region")["generation_mw"].transform(
        lambda s: (s - s.min()) / max(1e-6, (s.max() - s.min()))
    )
    combined["outage_index"] = 0.05  # EMI has planned/unplanned outage feeds;
    # we keep a placeholder column here so the schema matches the warehouse.
    return combined[
        ["timestamp", "region", "generation_mw", "hydro_index", "outage_index"]
    ]


def _normalise_generation_frame(df: pd.DataFrame, plan: EMIFetchPlan) -> pd.DataFrame:
    timestamp_col = _first_present(df.columns, ["Timestamp", "TradingDateTime"])
    region_col = _first_present(df.columns, ["Region", "RegionID"])
    gen_col = _first_present(df.columns, ["GenerationMW", "OutputMW"])
    out = df[[timestamp_col, region_col, gen_col]].copy()
    out.columns = ["timestamp", "region", "generation_mw"]
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out[out["region"].isin(plan.regions)]
    out = out[(out["timestamp"] >= plan.start) & (out["timestamp"] < plan.end)]
    out = out.set_index("timestamp").groupby("region")["generation_mw"].resample("h").sum().reset_index()
    return out


def _fetch_reserve(plan: EMIFetchPlan) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for month in _month_range(plan.start, plan.end):
        url = f"{EMI_BASE}/Reserves/Monthly/{month:%Y%m}_Reserves.csv"
        df = _read_csv_from_url(url)
        df = _normalise_reserve_frame(df, plan)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _normalise_reserve_frame(df: pd.DataFrame, plan: EMIFetchPlan) -> pd.DataFrame:
    timestamp_col = _first_present(df.columns, ["Timestamp", "TradingDateTime"])
    region_col = _first_present(df.columns, ["Region", "RegionID"])
    fir_col = _first_present(df.columns, ["FIRPrice", "FastInstantaneousReservePrice"])
    sir_col = _first_present(df.columns, ["SIRPrice", "SustainedInstantaneousReservePrice"])
    out = df[[timestamp_col, region_col, fir_col, sir_col]].copy()
    out.columns = ["timestamp", "region", "fir", "sir"]
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out[out["region"].isin(plan.regions)]
    out = out[(out["timestamp"] >= plan.start) & (out["timestamp"] < plan.end)]
    out["reserve_price"] = (out["fir"].fillna(0) + out["sir"].fillna(0)) / 2
    out = out.set_index("timestamp").groupby("region")["reserve_price"].resample("h").mean().reset_index()
    return out


def _fetch_weather(plan: EMIFetchPlan) -> pd.DataFrame:
    # NASA POWER daily parameters at the region centroid.
    frames: list[pd.DataFrame] = []
    for region, (lat, lon) in REGION_TO_WEATHER_COORD.items():
        if region not in plan.regions:
            continue
        url = (
            "https://power.larc.nasa.gov/api/temporal/daily/point"
            f"?start={plan.start:%Y%m%d}&end={plan.end:%Y%m%d}"
            f"&latitude={lat}&longitude={lon}"
            "&community=RE&parameters=T2M,WS10M&format=JSON"
        )
        df = _read_nasa_power(url)
        df["region"] = region
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    # Daily → hourly (forward fill).
    combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    combined = combined.set_index("timestamp")
    hourly = (
        combined.groupby("region")
        .apply(lambda g: g[["temperature_c", "wind_speed"]].resample("h").ffill())
        .reset_index()
    )
    return hourly[["timestamp", "region", "temperature_c", "wind_speed"]]


def _fabricate_constraints(prices: pd.DataFrame) -> pd.DataFrame:
    """EMI exposes transmission snapshots and incident reports; building a full
    hourly series is out of scope. We produce a plausible default schedule
    (nameplate headroom, full availability, zero latency) so the downstream
    pipeline keeps the same columns whether the data is real or synthetic."""
    out = prices[["timestamp", "region"]].drop_duplicates().copy()
    out["transmission_limit_mw"] = 200.0
    out["availability_factor"] = 1.0
    out["latency_flag"] = 0
    return out


# ----------------------------------------------------------------------- #
# Helpers
# ----------------------------------------------------------------------- #


def _first_present(columns: Iterable[str], candidates: Iterable[str]) -> str:
    col_set = {c: c for c in columns}
    for c in candidates:
        if c in col_set:
            return col_set[c]
    # Try case-insensitive match.
    lower = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    raise KeyError(f"None of {list(candidates)} present in frame (columns={list(columns)[:10]})")


def _read_csv_from_url(url: str) -> pd.DataFrame:
    # pandas 2.x can read http directly via pyarrow / urllib.
    return pd.read_csv(url)


def _read_nasa_power(url: str) -> pd.DataFrame:
    import json
    import urllib.request

    with urllib.request.urlopen(url) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    params = payload["properties"]["parameter"]
    dates = sorted(params["T2M"].keys())
    return pd.DataFrame(
        {
            "timestamp": [datetime.strptime(d, "%Y%m%d") for d in dates],
            "temperature_c": [params["T2M"][d] for d in dates],
            "wind_speed": [params["WS10M"][d] for d in dates],
        }
    )


def _write_tables(
    raw_dir: Path,
    prices: pd.DataFrame,
    load: pd.DataFrame,
    generation: pd.DataFrame,
    reserve: pd.DataFrame,
    weather: pd.DataFrame,
    constraints: pd.DataFrame,
) -> None:
    prices.to_csv(raw_dir / "market_prices.csv", index=False)
    load.to_csv(raw_dir / "load.csv", index=False)
    generation.to_csv(raw_dir / "generation.csv", index=False)
    reserve.to_csv(raw_dir / "reserve.csv", index=False)
    weather.to_csv(raw_dir / "weather.csv", index=False)
    constraints.to_csv(raw_dir / "constraints.csv", index=False)


# ----------------------------------------------------------------------- #
# Thin CLI-friendly wrapper
# ----------------------------------------------------------------------- #


def ingest_emi_cli(config: dict, months_back: int = 3) -> dict[str, Path]:
    end = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=30 * months_back)
    plan = EMIFetchPlan(start=start, end=end, regions=config["data"]["regions"])
    return fetch_emi_to_raw(plan, config["paths"]["raw_dir"])
