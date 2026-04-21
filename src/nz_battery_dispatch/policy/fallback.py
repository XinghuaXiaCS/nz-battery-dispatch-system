from __future__ import annotations

from typing import Any


def threshold_fallback(row: Any, state: dict, config: dict) -> dict:
    current_price = float(row["price"])
    p50 = float(row["pred_p50"])
    soc = float(state["soc"])
    reserve_price = float(row["reserve_price"])

    charge_thr = config["spread_to_charge_threshold"]
    discharge_thr = config["spread_to_discharge_threshold"]
    spread = p50 - current_price

    if spread >= charge_thr and soc < 0.85:
        action = "charge"
    elif spread <= -discharge_thr and soc > 0.25:
        action = "discharge"
    else:
        action = "hold"

    return {
        "action": action,
        "energy_mw": 20.0 if action != "hold" else 0.0,
        "reserve_mw": 10.0 if reserve_price > config["reserve_price_threshold"] and action != "discharge" else 0.0,
        "reason_codes": ["FALLBACK_POLICY_USED"],
    }
