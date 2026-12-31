"""Tests for parameter validation in TWE and ADTW."""

import numpy as np
import pytest

from aeon.distances import (
    adtw_cost_matrix,
    adtw_distance,
    adtw_pairwise_distance,
    twe_cost_matrix,
    twe_distance,
    twe_pairwise_distance,
)

X = np.array([0.0, 1.0, 2.0, 3.0])
Y = np.array([0.0, 1.0, 2.0, 4.0])


@pytest.mark.parametrize("value", [-0.5, -1.0, float("nan")])
@pytest.mark.parametrize(
    "functions, param",
    [
        ((twe_distance, twe_cost_matrix, twe_pairwise_distance), "nu"),
        ((twe_distance, twe_cost_matrix, twe_pairwise_distance), "lmbda"),
        ((adtw_distance, adtw_cost_matrix, adtw_pairwise_distance), "warp_penalty"),
    ],
)
def test_negative_penalty_raises(functions, param, value):
    """A negative or NaN penalty would give negative distances, so it must raise."""
    distance, cost_matrix, pairwise = functions
    match = f"{param} must be a non-negative number"
    with pytest.raises(ValueError, match=match):
        distance(X, Y, **{param: value})
    with pytest.raises(ValueError, match=match):
        cost_matrix(X, Y, **{param: value})
    with pytest.raises(ValueError, match=match):
        pairwise(X.reshape(1, 1, -1), **{param: value})


@pytest.mark.parametrize("param", ["nu", "lmbda"])
def test_twe_zero_penalty_allowed(param):
    """Zero is a valid value for the TWE penalties."""
    assert twe_distance(X, Y, **{param: 0.0}) >= 0
