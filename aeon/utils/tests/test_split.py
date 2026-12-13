"""Tests for SplitsTimeSeries."""

import numpy as np
import pytest

from aeon.utils.split import split_series

X = np.arange(10)
testdata = [
    (X, 2, [np.array([0, 1, 2, 3, 4]), np.array([5, 6, 7, 8, 9])]),
    (X, 3, [np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([6, 7, 8, 9])]),
]


@pytest.mark.parametrize("X,n_intervals,expected", testdata)
def test_split_series(X, n_intervals, expected):
    """Test the splitting of a time series into multiple intervals."""
    res = split_series(X, n_intervals)

    assert len(res) == n_intervals
    for x, y in zip(res, expected):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("n_timepoints", [8, 13, 100, 251])
def test_split_series_n_intervals(n_timepoints):
    """Test the number and sizes of intervals for every valid n_intervals."""
    X = np.arange(n_timepoints)
    for n_intervals in range(1, n_timepoints + 1):
        res = split_series(X, n_intervals)

        assert len(res) == n_intervals
        np.testing.assert_array_equal(np.concatenate(res), X)
        sizes = [len(x) for x in res]
        assert min(sizes) == n_timepoints // n_intervals
        assert max(sizes) - min(sizes) <= 1
