"""Tests for mean_average."""

import numpy as np
import pytest

from aeon.clustering.averaging import mean_average


@pytest.mark.parametrize("n_channels,n_timepoints", [(1, 5), (3, 10)])
def test_mean_average_single_case(n_channels, n_timepoints):
    """Test that mean_average returns a 2D array for a single time series."""
    X = np.arange(n_channels * n_timepoints, dtype=float).reshape(
        1, n_channels, n_timepoints
    )
    result = mean_average(X)

    assert result.shape == (n_channels, n_timepoints)
    assert np.array_equal(result, X[0])


def test_mean_average_multiple_cases():
    """Test that mean_average computes the elementwise mean across cases."""
    X = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
        ]
    )
    result = mean_average(X)

    assert result.shape == (2, 3)
    assert np.allclose(result, np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]))


def test_mean_average_empty():
    """Test that mean_average returns the empty input without crashing."""
    X = np.empty((0, 2, 5), dtype=float)
    result = mean_average(X)

    assert result.shape == (0, 2, 5)
