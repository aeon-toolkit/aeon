"""Tests for LCSS distance."""

import numpy as np
import pytest

from aeon.distances import lcss_cost_matrix, lcss_distance, lcss_pairwise_distance


@pytest.mark.parametrize("epsilon", [-0.5, float("nan")])
def test_lcss_negative_epsilon_raises(epsilon):
    """A negative/NaN matching threshold must raise."""
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 1.0, 2.0, 4.0])
    match = "epsilon must be a non-negative number"
    with pytest.raises(ValueError, match=match):
        lcss_distance(x, y, epsilon=epsilon)
    with pytest.raises(ValueError, match=match):
        lcss_cost_matrix(x, y, epsilon=epsilon)
    with pytest.raises(ValueError, match=match):
        lcss_pairwise_distance(x.reshape(1, 1, -1), epsilon=epsilon)
