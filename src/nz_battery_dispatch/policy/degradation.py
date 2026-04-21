from __future__ import annotations


def degradation_cost(energy_mwh: float, cost_per_mwh: float) -> float:
    return max(0.0, energy_mwh) * cost_per_mwh
