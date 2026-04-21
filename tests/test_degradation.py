from nz_battery_dispatch.policy.degradation import degradation_cost


def test_degradation_cost_positive():
    assert degradation_cost(10, 6.5) == 65.0
    assert degradation_cost(-5, 6.5) == 0.0
