import pandas as pd

from nz_battery_dispatch.monitoring.drift import population_stability_index


def test_psi_zero_like_for_same_distribution():
    a = pd.Series([1, 2, 3, 4, 5] * 20)
    b = pd.Series([1, 2, 3, 4, 5] * 20)
    assert population_stability_index(a, b) < 0.05
