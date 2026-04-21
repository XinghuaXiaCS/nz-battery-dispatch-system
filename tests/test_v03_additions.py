"""Tests for the v0.3.0 additions: TFT, DSAC, MLflow tracking, EMI ingestion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------- #
# TFT forecaster
# ---------------------------------------------------------------------- #


def _make_synthetic_price_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    hour = ts.hour
    price = 100 + 30 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 5, n)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "price": price,
            "lag_1": np.roll(price, 1),
            "lag_2": np.roll(price, 2),
            "hour": hour,
            "dow": ts.dayofweek,
            "target_price_t_plus_1": np.roll(price, -1),
        }
    )


def test_tft_fit_predict_monotonic_quantiles():
    torch = pytest.importorskip("torch")  # noqa: F841
    from nz_battery_dispatch.forecasting.tft import TFTConfig, TFTForecaster

    df = _make_synthetic_price_frame(400)
    cfg = TFTConfig(
        hidden_dim=8, n_heads=2, encoder_len=16, max_epochs=3, batch_size=64, patience=2
    )
    model = TFTForecaster(cfg)
    model.fit(df.iloc[:350], feature_cols=["lag_1", "lag_2", "hour", "dow"],
              target_col="target_price_t_plus_1")
    pred = model.predict(df.iloc[300:]).dropna(subset=["pred_p50"])
    assert len(pred) > 0
    assert (pred["pred_p10"] <= pred["pred_p50"]).all()
    assert (pred["pred_p50"] <= pred["pred_p90"]).all()


def test_tft_variable_importance_sums_to_one_ish():
    pytest.importorskip("torch")
    from nz_battery_dispatch.forecasting.tft import TFTConfig, TFTForecaster

    df = _make_synthetic_price_frame(300)
    cfg = TFTConfig(hidden_dim=8, encoder_len=16, max_epochs=2, batch_size=64, patience=1)
    model = TFTForecaster(cfg)
    features = ["lag_1", "lag_2", "hour", "dow"]
    model.fit(df.iloc[:250], feature_cols=features, target_col="target_price_t_plus_1")
    imp = model.variable_importance(df.iloc[200:])
    assert set(imp["feature"]) == set(features)
    # Softmax weights per timestep sum to 1; averaging across batch/time keeps
    # them near 1 in total.
    assert 0.9 <= imp["importance"].sum() <= 1.1


# ---------------------------------------------------------------------- #
# DSAC policy
# ---------------------------------------------------------------------- #


def _make_scored_frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    hour = ts.hour
    price = 100 + 30 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 3, n)
    p50 = np.roll(price, -1)
    p50[-1] = price[-1]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "region": "CNI",
            "price": price,
            "pred_p10": p50 - 10,
            "pred_p50": p50,
            "pred_p90": p50 + 10,
            "interval_width": np.full(n, 20.0),
            "reserve_price": np.full(n, 15.0),
            "latency_flag": np.zeros(n, dtype=int),
            "transmission_limit_mw": np.full(n, 200.0),
            "availability_factor": np.ones(n),
            "hour": hour,
            "month": ts.month,
        }
    )


def _battery_policy_cfg() -> tuple[dict, dict]:
    battery = {
        "capacity_mwh": 150.0, "power_mw": 50.0, "min_soc": 0.1, "max_soc": 0.95,
        "initial_soc": 0.5, "charge_efficiency": 0.95, "discharge_efficiency": 0.95,
        "degradation_cost_per_mwh": 6.5, "operating_penalty_per_action": 1.5,
        "max_daily_cycles": 1.2, "reserve_share_cap": 0.4, "reserve_capacity_factor": 0.05,
        "max_ramp_mw": 40.0,
    }
    policy = {
        "spread_to_charge_threshold": 6.0, "spread_to_discharge_threshold": 8.0,
        "high_uncertainty_spread": 35.0, "low_confidence_threshold": 0.4,
        "price_spike_threshold": 190.0, "reserve_price_threshold": 35.0,
        "fallback_policy": "threshold", "volatility_window": 24, "dynamic_risk": {},
    }
    return battery, policy


def test_dsac_trains_and_produces_valid_decisions():
    pytest.importorskip("torch")
    from nz_battery_dispatch.policy.dsac import BatteryEnv, DSACAgent, DSACConfig
    from nz_battery_dispatch.policy.policy_engine import PolicyState

    battery, policy = _battery_policy_cfg()
    cfg = {"battery": battery, "policy": policy}
    scored = _make_scored_frame(200)
    env = BatteryEnv(scored, cfg)
    dsac_cfg = DSACConfig(
        episodes=2, steps_per_episode=40, warmup_steps=40, batch_size=32,
        buffer_size=500, n_quantiles=9,
    )
    agent = DSACAgent(config=dsac_cfg, battery_cfg=battery, policy_cfg=policy)
    metrics = agent.train(env)
    assert "mean_episode_reward" in metrics

    # Decision sanity
    row = scored.iloc[5]
    out = agent.decide(row, PolicyState(soc=0.5))
    assert out["action"] in {"charge", "hold", "discharge"}
    assert 0.0 <= out["confidence"] <= 1.0
    assert "POLICY_DSAC" in out["reason_codes"]


def test_dsac_policy_integrates_with_backtester():
    pytest.importorskip("torch")
    from nz_battery_dispatch.backtesting.simulator import run_backtest
    from nz_battery_dispatch.policy.dsac import BatteryEnv, DSACAgent, DSACConfig

    battery, policy = _battery_policy_cfg()
    cfg = {"battery": battery, "policy": policy}
    scored = _make_scored_frame(150)
    env = BatteryEnv(scored, cfg)
    dsac_cfg = DSACConfig(
        episodes=1, steps_per_episode=40, warmup_steps=20, batch_size=32,
        buffer_size=200, n_quantiles=9,
    )
    agent = DSACAgent(config=dsac_cfg, battery_cfg=battery, policy_cfg=policy)
    agent.train(env)
    _, metrics = run_backtest(scored, cfg, policy=agent)
    # Just verify the pipeline produces the expected keys.
    for key in [
        "realised_pnl", "action_share_charge", "action_share_hold",
        "action_share_discharge", "equivalent_cycles",
    ]:
        assert key in metrics


# ---------------------------------------------------------------------- #
# MLflow wrapper — no-op behaviour
# ---------------------------------------------------------------------- #


def test_mlflow_wrapper_survives_with_or_without_mlflow():
    from nz_battery_dispatch.tracking import (
        log_file, log_json, log_metrics, log_params_flat, start_run,
    )

    # Both code paths (HAS / HAS_NOT mlflow) must not raise on these calls.
    with start_run("nz-battery-test", "unit-test-run", tags={"suite": "ci"}):
        log_params_flat({"a": 1, "nested": {"b": "x", "c": [1, 2, 3]}})
        log_metrics({"foo": 1.0, "bar": None, "baz": "not_numeric"})


# ---------------------------------------------------------------------- #
# EMI ingestion — schema normalisation
# ---------------------------------------------------------------------- #


def test_emi_first_present_handles_case_and_missing():
    from nz_battery_dispatch.data.emi import _first_present

    cols = ["TradingDateTime", "Region", "PRICE"]
    assert _first_present(cols, ["Timestamp", "TradingDateTime"]) == "TradingDateTime"
    assert _first_present(cols, ["Price"]) == "PRICE"
    with pytest.raises(KeyError):
        _first_present(cols, ["MissingCol"])


def test_emi_fallback_produces_valid_raw_csvs(tmp_path):
    """When fetching fails and allow_fallback=True, the raw CSV schema is still
    the one the warehouse expects (so the rest of the pipeline keeps working)."""
    import datetime as dt

    from nz_battery_dispatch.data.emi import EMIFetchPlan, fetch_emi_to_raw

    plan = EMIFetchPlan(
        start=dt.datetime(2024, 1, 1),
        end=dt.datetime(2024, 1, 15),
        regions=["CNI"],
        allow_fallback=True,
    )
    # Force fetch to fail by pointing at a directory that definitely isn't
    # reachable; the synthetic fallback should kick in.
    paths = fetch_emi_to_raw(plan, raw_dir=tmp_path)
    required = {"market_prices", "load", "generation", "reserve", "weather", "constraints"}
    assert required <= set(paths.keys())
    for tbl, p in paths.items():
        assert p.exists(), f"{tbl} CSV missing"
        df = pd.read_csv(p, nrows=2)
        assert "timestamp" in df.columns
        assert "region" in df.columns
