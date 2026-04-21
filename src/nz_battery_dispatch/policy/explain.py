from __future__ import annotations


def build_reason_codes(action: str, *, current_price: float, p10: float, p50: float, p90: float, soc: float,
                       reserve_price: float, uncertainty_threshold: float, reserve_threshold: float) -> list[str]:
    reasons: list[str] = []
    if p90 - p10 >= uncertainty_threshold:
        reasons.append("HIGH_FORECAST_UNCERTAINTY")
    if p50 > current_price:
        reasons.append("MEDIAN_PRICE_ABOVE_CURRENT")
    if p50 < current_price:
        reasons.append("MEDIAN_PRICE_BELOW_CURRENT")
    if p90 > current_price + 15:
        reasons.append("UPSIDE_OPTIONALITY_PRESENT")
    if reserve_price >= reserve_threshold:
        reasons.append("RESERVE_OPTION_ACTIVE")
    if soc <= 0.2:
        reasons.append("LOW_SOC")
    elif soc >= 0.8:
        reasons.append("HIGH_SOC")
    else:
        reasons.append("SOC_AVAILABLE")

    action_map = {
        "charge": "ACTION_CHARGE",
        "discharge": "ACTION_DISCHARGE",
        "hold": "ACTION_HOLD",
    }
    reasons.append(action_map[action])
    return reasons
