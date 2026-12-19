"""Tests for ShapeDTW distance."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from aeon.distances import shape_dtw_alignment_path, shape_dtw_distance


def _reference_shape_dtw(x, y, reach):
    """Brute force ShapeDTW with the identity descriptor.

    DTW over the padded subsequences of length ``2 * reach + 1``, then the raw
    squared cost of the original points along the backtracked path.
    """
    x_pad = np.pad(x, [(0, 0), (reach, reach)], mode="edge")
    y_pad = np.pad(y, [(0, 0), (reach, reach)], mode="edge")
    width = 2 * reach + 1
    n, m = x.shape[1], y.shape[1]
    x_desc = [x_pad[:, i : i + width].ravel() for i in range(n)]
    y_desc = [y_pad[:, j : j + width].ravel() for j in range(m)]

    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(n):
        for j in range(m):
            local = np.sum((x_desc[i] - y_desc[j]) ** 2)
            cost[i + 1, j + 1] = local + min(cost[i, j], cost[i, j + 1], cost[i + 1, j])

    i, j = n, m
    dist = 0.0
    while (i, j) != (0, 0):
        dist += np.sum((x[:, i - 1] - y[:, j - 1]) ** 2)
        moves = [(i - 1, j - 1), (i, j - 1), (i - 1, j)]
        i, j = min(moves, key=lambda cell: cost[cell])
    return dist


def test_shape_dtw_backtrack_reaches_origin():
    """The distance includes every cell up to (0, 0) on an edge path.

    The path runs along the first row of the cost matrix, which the backtrack
    used to leave early by wrapping round to the last row.
    """
    x = np.array([3.0, 3.0])
    y = np.array([0.0, 3.0, 3.0])

    path, cost = shape_dtw_alignment_path(x, y, reach=1)

    assert path == [(0, 0), (0, 1), (1, 2)]
    assert shape_dtw_distance(x, y, reach=1) == 9.0
    assert cost == 9.0


@pytest.mark.parametrize("n_channels", [1, 3])
def test_shape_dtw_matches_reference(n_channels):
    """shape_dtw_distance matches a brute force reference on random series.

    The distance must also equal the raw cost along the returned alignment path.
    """
    rng = np.random.default_rng(0)
    for _ in range(50):
        n, m = rng.integers(2, 25, size=2)
        reach = int(rng.choice([1, 2, 5, 15]))
        x = rng.normal(size=(n_channels, n))
        y = rng.normal(size=(n_channels, m))
        _x, _y = (x[0], y[0]) if n_channels == 1 else (x, y)

        dist = shape_dtw_distance(_x, _y, reach=reach)
        path, path_dist = shape_dtw_alignment_path(_x, _y, reach=reach)
        path_cost = sum(np.sum((x[:, i] - y[:, j]) ** 2) for i, j in path)

        assert_allclose(dist, _reference_shape_dtw(x, y, reach))
        assert_allclose(dist, path_cost)
        assert_allclose(path_dist, dist)
