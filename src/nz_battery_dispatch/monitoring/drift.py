from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected = expected.dropna().astype(float)
    actual = actual.dropna().astype(float)
    if expected.empty or actual.empty:
        return 0.0

    quantiles = np.unique(np.quantile(expected, q=np.linspace(0, 1, bins + 1)))
    if len(quantiles) <= 2:
        return 0.0

    expected_bins = pd.cut(expected, bins=quantiles, include_lowest=True)
    actual_bins = pd.cut(actual, bins=quantiles, include_lowest=True)

    expected_dist = expected_bins.value_counts(normalize=True, sort=False).replace(0, 1e-6)
    actual_dist = actual_bins.value_counts(normalize=True, sort=False).reindex(expected_dist.index).fillna(1e-6)
    expected_dist = expected_dist.replace(0, 1e-6)
    actual_dist = actual_dist.replace(0, 1e-6)

    psi = ((actual_dist - expected_dist) * np.log(actual_dist / expected_dist)).sum()
    return float(psi)


def ks_like_statistic(expected: pd.Series, actual: pd.Series) -> float:
    expected = np.sort(expected.dropna().astype(float).to_numpy())
    actual = np.sort(actual.dropna().astype(float).to_numpy())
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    all_vals = np.sort(np.unique(np.concatenate([expected, actual])))
    ecdf_expected = np.searchsorted(expected, all_vals, side="right") / len(expected)
    ecdf_actual = np.searchsorted(actual, all_vals, side="right") / len(actual)
    return float(np.max(np.abs(ecdf_expected - ecdf_actual)))
