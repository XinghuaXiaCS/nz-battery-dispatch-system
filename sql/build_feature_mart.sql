
CREATE OR REPLACE TABLE feature_mart AS
WITH base AS (
    SELECT
        p.timestamp,
        p.region,
        p.price,
        l.load_mw,
        g.generation_mw,
        g.hydro_index,
        g.outage_index,
        r.reserve_price,
        w.temperature_c,
        w.wind_speed,
        c.transmission_limit_mw,
        c.availability_factor,
        c.latency_flag,
        EXTRACT(hour FROM p.timestamp) AS hour,
        EXTRACT(dow FROM p.timestamp) AS dow,
        EXTRACT(month FROM p.timestamp) AS month,
        CASE WHEN EXTRACT(dow FROM p.timestamp) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend
    FROM raw_prices p
    LEFT JOIN raw_load l USING (timestamp, region)
    LEFT JOIN raw_generation g USING (timestamp, region)
    LEFT JOIN raw_reserve r USING (timestamp, region)
    LEFT JOIN raw_weather w USING (timestamp, region)
    LEFT JOIN raw_constraints c USING (timestamp, region)
),
lags AS (
    SELECT
        *,
        LAG(price, 1) OVER (PARTITION BY region ORDER BY timestamp) AS lag_1,
        LAG(price, 2) OVER (PARTITION BY region ORDER BY timestamp) AS lag_2,
        LAG(price, 24) OVER (PARTITION BY region ORDER BY timestamp) AS lag_24,
        AVG(price) OVER (
            PARTITION BY region ORDER BY timestamp
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        ) AS roll_mean_24,
        STDDEV_SAMP(price) OVER (
            PARTITION BY region ORDER BY timestamp
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        ) AS roll_std_24
    FROM base
)
SELECT
    *,
    COALESCE(roll_mean_24 - lag_24, 0.0) AS spread_24,
    LEAD(price, 1) OVER (PARTITION BY region ORDER BY timestamp) AS target_price_t_plus_1
FROM lags
WHERE lag_24 IS NOT NULL;
