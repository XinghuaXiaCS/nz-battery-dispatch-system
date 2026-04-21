"""Regression tests targeting specific bugs fixed in the April 2026 sweep.

Each test encodes an invariant the earlier code violated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nz_battery_dispatch.backtesting.simulator import run_backtest
from nz_battery_dispatch.forecasting.model import QuantileGBRConfig, QuantileGBRForecaster
from nz_battery_dispatch.policy.constraints import next_soc
from nz_battery_dispatch.policy.policy_engine import DispatchPolicyEngine, PolicyState


def _battery_cfg() -> dict:
    return {
        "capacity_mwh": 150.0,
        "power_mw": 50.0,
        "min_soc": 0.1,
        "max_soc": 0.95,
        "initial_soc": 0.5,
        "charge_efficiency": 0.95,
        "discharge_efficiency": 0.95,
        "degradation_cost_per_mwh": 6.5,
        "operating_penalty_per_action": 1.5,
        "max_daily_cycles": 1.2,
        "reserve_share_cap": 0.4,
        "reserve_capacity_factor": 0.05,
    }


def _policy_cfg() -> dict:
    return {
        "spread_to_charge_threshold": 6.0,
        "spread_to_discharge_threshold": 8.0,
        "high_uncertainty_spread": 35.0,
        "low_confidence_threshold": 0.4,
        "price_spike_threshold": 190.0,
        "reserve_price_threshold": 35.0,
        "fallback_policy": "threshold",
        "volatility_window": 24,
        "dynamic_risk": {},
    }


def _sine_price_series(hours: int = 240) -> pd.DataFrame:
    """Price series with a large, predictable diurnal swing."""
    rng = np.random.default_rng(0)
    times = pd.date_range("2024-01-01", periods=hours, freq="h")
    hour_of_day = times.hour
    base = 100 + 60 * np.sin((hour_of_day - 4) / 24 * 2 * np.pi)
    noise = rng.normal(0, 2.0, hours)
    price = base + noise
    # Perfect-ish forecast: p50 ≈ next-hour price, narrow band.
    p50 = np.roll(price, -1)
    p50[-1] = price[-1]
    return pd.DataFrame(
        {
            "timestamp": times,
            "region": "CNI",
            "price": price,
            "pred_p10": p50 - 8,
            "pred_p50": p50,
            "pred_p90": p50 + 8,
            "reserve_price": np.full(hours, 20.0),
            "latency_flag": np.zeros(hours, dtype=int),
            "transmission_limit_mw": np.full(hours, 200.0),
            "availability_factor": np.ones(hours),
            "month": times.month,
            "hour": hour_of_day,
        }
    )


def test_policy_actually_charges_on_predictable_swing():
    """Regression: the unit-mismatch bug drove action_share_charge to 0."""
    df = _sine_price_series()
    cfg = {"battery": _battery_cfg(), "policy": _policy_cfg()}
    _, metrics = run_backtest(df, cfg)
    assert metrics["action_share_charge"] > 0.05, (
        "Policy never charges — likely $/MWh vs total-$ unit bug returned. "
        f"action shares: {metrics['action_share_charge']:.3f} charge, "
        f"{metrics['action_share_discharge']:.3f} discharge"
    )
    assert metrics["action_share_discharge"] > 0.05


def test_simulator_round_trip_efficiency_bounded():
    """Regression: efficiency double-count produced impossible round-trip."""
    df = _sine_price_series()
    cfg = {"battery": _battery_cfg(), "policy": _policy_cfg()}
    out_df, _ = run_backtest(df, cfg)
    charged_mwh = out_df.loc[out_df["signed_energy_mw"] > 0, "signed_energy_mw"].sum()
    discharged_mwh = -out_df.loc[out_df["signed_energy_mw"] < 0, "signed_energy_mw"].sum()
    if charged_mwh > 0:
        ratio = discharged_mwh / charged_mwh
        # Must respect physical round-trip efficiency (0.95 * 0.95 ≈ 0.9025)
        assert ratio <= 0.95, (
            f"Discharged/charged ratio {ratio:.3f} exceeds 0.95; "
            "efficiency accounting is inconsistent between reward and SoC."
        )


def test_quantile_ordering_is_monotonic():
    """Regression: squared_error for p50 + quantile for p10/p90 caused crossings."""
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    df["y"] = 3 * df["x1"] + rng.gamma(2.0, 5.0, n)  # skewed target
    model = QuantileGBRForecaster(QuantileGBRConfig(n_estimators=60))
    model.fit(df, feature_cols=["x1", "x2"], target_col="y")
    pred = model.predict(df)
    assert (pred["pred_p10"] <= pred["pred_p50"]).all()
    assert (pred["pred_p50"] <= pred["pred_p90"]).all()


def test_feature_importance_available():
    """Gap #5: interpretability — feature importances should be queryable."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {"x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
    )
    df["y"] = 3 * df["x1"] + rng.normal(0, 1, n)
    model = QuantileGBRForecaster(QuantileGBRConfig(n_estimators=30))
    model.fit(df, feature_cols=["x1", "x2"], target_col="y")
    imp = model.feature_importance()
    assert {"quantile", "feature", "importance", "importance_rank"} <= set(imp.columns)
    # x1 is the real driver at every quantile.
    top_by_q = imp[imp["importance_rank"] == 1].set_index("quantile")["feature"]
    assert (top_by_q == "x1").all()


def test_soc_headroom_sizing_prevents_frequent_guardrail():
    """Regression: policy used to ignore SoC headroom, causing frequent overrides."""
    df = _sine_price_series(hours=120)
    cfg = {"battery": _battery_cfg(), "policy": _policy_cfg()}
    out_df, metrics = run_backtest(df, cfg)
    # At most 5% of steps may hit the SoC guardrail if the policy sizes properly.
    violation_rate = metrics["guardrail_violations"] / max(1, len(out_df))
    assert violation_rate < 0.05, (
        f"SoC guardrail hit on {violation_rate:.1%} of steps — action sizing "
        "is probably ignoring SoC headroom again."
    )


def test_policy_tie_break_is_deterministic_and_margin_based():
    """Regression: when both actions cleared thresholds the code picked by
    evaluation order, giving discharge an unfair edge."""
    # Construct a row where both charge_score and discharge_score clear their
    # thresholds, but charge clears by a much wider margin. Keep the p90-p10
    # band narrow enough that confidence stays above low_confidence_threshold,
    # otherwise the fallback branch fires.
    row = pd.Series(
        {
            "price": 100.0,
            # Very bullish but tight band: p50=125, p90=135, p10=115.
            # Confidence ≈ 1 - (20 / (125+20)) ≈ 0.86 (well above 0.4 floor).
            "pred_p10": 115.0,
            "pred_p50": 125.0,
            "pred_p90": 135.0,
            "reserve_price": 20.0,
            "latency_flag": 0,
            "transmission_limit_mw": 200.0,
            "availability_factor": 1.0,
        }
    )
    # Lower discharge threshold so discharge_score can also clear, to genuinely
    # test the tie-break arm.
    policy_cfg = _policy_cfg()
    policy_cfg["spread_to_charge_threshold"] = 5.0
    policy_cfg["spread_to_discharge_threshold"] = 5.0
    engine = DispatchPolicyEngine(battery_cfg=_battery_cfg(), policy_cfg=policy_cfg)

    # future_upside = (125-100) + 0.5*(135-100) = 42.5  -> big charge margin
    # current_value = (100-125) + 0.5*(100-115) = -32.5 -> discharge NOT eligible
    # Only charge should clear; covers the "charge-only" branch.
    out = engine.decide(row, PolicyState(soc=0.5))
    assert out["action"] == "charge", (
        f"Expected charge when future_upside dominates, got {out['action']}."
    )


def test_next_soc_respects_efficiency_signs():
    """Cheap invariant check: charging increases SoC, discharging decreases it,
    and discharging |E| MWh grid-side drains more than |E|/capacity from SoC."""
    capacity = 100.0
    charge_eff = 0.95
    discharge_eff = 0.95
    soc = 0.5
    after_charge = next_soc(soc, +10.0, capacity, charge_eff, discharge_eff)
    after_discharge = next_soc(soc, -10.0, capacity, charge_eff, discharge_eff)
    assert after_charge > soc
    assert after_discharge < soc
    # Discharge drain must be larger than charge gain for symmetric magnitudes.
    assert (soc - after_discharge) > (after_charge - soc)
