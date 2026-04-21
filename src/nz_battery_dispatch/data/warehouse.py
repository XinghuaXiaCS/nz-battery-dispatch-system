from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from nz_battery_dispatch.utils.logging_utils import get_logger

LOGGER = get_logger(__name__)

# Default SQL directory is the `sql/` folder next to this package (repo root).
# Overridable via config["paths"]["sql_dir"] for tests / alternate layouts.
_DEFAULT_SQL_DIR = Path(__file__).resolve().parents[3] / "sql"


def _resolve_sql_dir(config: dict) -> Path:
    cfg_dir = config.get("paths", {}).get("sql_dir")
    if cfg_dir:
        p = Path(cfg_dir)
        if p.is_absolute() and p.exists():
            return p
    if _DEFAULT_SQL_DIR.exists():
        return _DEFAULT_SQL_DIR
    # Fallback to CWD-relative, for the common case of running from repo root.
    return Path("sql")


def _read_sql(sql_dir: Path, name: str) -> str:
    with open(sql_dir / name, "r", encoding="utf-8") as f:
        return f.read()


def build_warehouse(config: dict) -> str:
    warehouse_path = Path(config["paths"]["warehouse_path"])
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(config["paths"]["raw_dir"])
    sql_dir = _resolve_sql_dir(config)

    con = duckdb.connect(str(warehouse_path))
    try:
        con.execute(_read_sql(sql_dir, "create_raw_tables.sql"))

        price = pd.read_csv(raw_dir / "market_prices.csv", parse_dates=["timestamp"])
        load = pd.read_csv(raw_dir / "load.csv", parse_dates=["timestamp"])
        generation = pd.read_csv(raw_dir / "generation.csv", parse_dates=["timestamp"])
        reserve = pd.read_csv(raw_dir / "reserve.csv", parse_dates=["timestamp"])
        weather = pd.read_csv(raw_dir / "weather.csv", parse_dates=["timestamp"])
        constraints = pd.read_csv(raw_dir / "constraints.csv", parse_dates=["timestamp"])

        con.register("price_df", price)
        con.register("load_df", load)
        con.register("generation_df", generation)
        con.register("reserve_df", reserve)
        con.register("weather_df", weather)
        con.register("constraints_df", constraints)

        con.execute("DELETE FROM raw_prices")
        con.execute("DELETE FROM raw_load")
        con.execute("DELETE FROM raw_generation")
        con.execute("DELETE FROM raw_reserve")
        con.execute("DELETE FROM raw_weather")
        con.execute("DELETE FROM raw_constraints")

        con.execute("INSERT INTO raw_prices SELECT * FROM price_df")
        con.execute("INSERT INTO raw_load SELECT * FROM load_df")
        con.execute("INSERT INTO raw_generation SELECT * FROM generation_df")
        con.execute("INSERT INTO raw_reserve SELECT * FROM reserve_df")
        con.execute("INSERT INTO raw_weather SELECT * FROM weather_df")
        con.execute("INSERT INTO raw_constraints SELECT * FROM constraints_df")

        con.execute(_read_sql(sql_dir, "build_feature_mart.sql"))
        con.execute(_read_sql(sql_dir, "train_view.sql"))
        con.execute(_read_sql(sql_dir, "inference_view.sql"))
    finally:
        con.close()

    LOGGER.info("Warehouse built at %s", warehouse_path)
    return str(warehouse_path)


def read_feature_mart(warehouse_path: str, region: str | None = None) -> pd.DataFrame:
    con = duckdb.connect(warehouse_path, read_only=True)
    try:
        if region:
            query = "SELECT * FROM feature_mart WHERE region = ? ORDER BY timestamp"
            df = con.execute(query, [region]).df()
        else:
            df = con.execute("SELECT * FROM feature_mart ORDER BY timestamp").df()
    finally:
        con.close()
    return df
