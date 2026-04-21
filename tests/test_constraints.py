from nz_battery_dispatch.policy.constraints import clip_power_to_constraints, next_soc


def test_clip_power_to_constraints():
    assert clip_power_to_constraints(80, 50, 40, 1.0) == 40
    assert clip_power_to_constraints(-80, 50, 40, 1.0) == -40


def test_clip_power_ramp_limit():
    # Previous dispatch was -30 MW (discharging). A swing to +50 must be
    # ramp-limited to previous + max_ramp.
    limited = clip_power_to_constraints(
        requested_mw=50.0,
        power_mw=50.0,
        transmission_limit_mw=50.0,
        availability_factor=1.0,
        previous_mw=-30.0,
        max_ramp_mw=20.0,
    )
    assert limited == -10.0  # -30 + 20


def test_next_soc_charge_and_discharge():
    soc = next_soc(0.5, 10, 100, 0.95, 0.95)
    assert soc > 0.5
    soc2 = next_soc(0.5, -10, 100, 0.95, 0.95)
    assert soc2 < 0.5
