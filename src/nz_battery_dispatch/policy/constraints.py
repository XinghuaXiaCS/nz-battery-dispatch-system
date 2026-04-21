from __future__ import annotations


def clip_power_to_constraints(
    requested_mw: float,
    power_mw: float,
    transmission_limit_mw: float,
    availability_factor: float,
    previous_mw: float = 0.0,
    max_ramp_mw: float | None = None,
) -> float:
    """Clip a requested dispatch to all physical and system constraints.

    Parameters
    ----------
    requested_mw : signed desired dispatch (positive = charge, negative = discharge)
    power_mw : battery nameplate power
    transmission_limit_mw : regional / node transmission headroom
    availability_factor : fraction of nameplate currently available (0..1)
    previous_mw : signed dispatch at the previous step, used for ramp limiting
    max_ramp_mw : maximum allowed change per step; None disables ramp limiting

    Returns
    -------
    signed clipped dispatch in MW (≡ MWh for a 1h step).
    """
    available = max(0.0, min(power_mw, transmission_limit_mw) * max(0.0, min(1.0, availability_factor)))
    bounded = max(-available, min(available, requested_mw))
    if max_ramp_mw is not None and max_ramp_mw > 0:
        low = previous_mw - max_ramp_mw
        high = previous_mw + max_ramp_mw
        bounded = max(low, min(high, bounded))
    return bounded


def next_soc(current_soc: float, energy_mwh: float, capacity_mwh: float, charge_eff: float, discharge_eff: float) -> float:
    """Update SoC under the GRID-SIDE energy convention.

    energy_mwh > 0: MWh drawn from the grid into the battery. Storage gain is
    energy_mwh * charge_eff.
    energy_mwh < 0: MWh delivered to the grid from the battery. Internal draw
    is |energy_mwh| / discharge_eff.
    """
    if energy_mwh >= 0:
        delta = (energy_mwh * charge_eff) / capacity_mwh
    else:
        delta = energy_mwh / (capacity_mwh * discharge_eff)
    return current_soc + delta
