import pandas as pd

from nz_battery_dispatch.policy.policy_engine import DispatchPolicyEngine, PolicyState


def test_policy_outputs_valid_action():
    row = pd.Series(
        {
            "price": 100.0,
            "pred_p10": 90.0,
            "pred_p50": 120.0,
            "pred_p90": 140.0,
            "reserve_price": 40.0,
            "latency_flag": 0,
            "transmission_limit_mw": 100.0,
            "availability_factor": 1.0,
        }
    )
    battery_cfg = {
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
    }
    policy_cfg = {
        "spread_to_charge_threshold": 10.0,
        "spread_to_discharge_threshold": 12.0,
        "high_uncertainty_spread": 35.0,
        "low_confidence_threshold": 0.4,
        "price_spike_threshold": 190.0,
        "reserve_price_threshold": 35.0,
        "fallback_policy": "threshold",
        "volatility_window": 24,
        "dynamic_risk": {},
    }
    engine = DispatchPolicyEngine(battery_cfg=battery_cfg, policy_cfg=policy_cfg)
    out = engine.decide(row, PolicyState(soc=0.5))
    assert out["action"] in {"charge", "hold", "discharge"}
    assert 0 <= out["confidence"] <= 1
