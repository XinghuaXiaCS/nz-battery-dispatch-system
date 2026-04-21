
CREATE TABLE IF NOT EXISTS raw_prices (
    timestamp TIMESTAMP,
    region VARCHAR,
    price DOUBLE
);

CREATE TABLE IF NOT EXISTS raw_load (
    timestamp TIMESTAMP,
    region VARCHAR,
    load_mw DOUBLE
);

CREATE TABLE IF NOT EXISTS raw_generation (
    timestamp TIMESTAMP,
    region VARCHAR,
    generation_mw DOUBLE,
    hydro_index DOUBLE,
    outage_index DOUBLE
);

CREATE TABLE IF NOT EXISTS raw_reserve (
    timestamp TIMESTAMP,
    region VARCHAR,
    reserve_price DOUBLE
);

CREATE TABLE IF NOT EXISTS raw_weather (
    timestamp TIMESTAMP,
    region VARCHAR,
    temperature_c DOUBLE,
    wind_speed DOUBLE
);

CREATE TABLE IF NOT EXISTS raw_constraints (
    timestamp TIMESTAMP,
    region VARCHAR,
    transmission_limit_mw DOUBLE,
    availability_factor DOUBLE,
    latency_flag INTEGER
);
