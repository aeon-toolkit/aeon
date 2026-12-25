"""Tests that barycenter averaging minimises the cost it was asked to minimise."""

import numpy as np
import pytest

from aeon.clustering.averaging import elastic_barycenter_average
from aeon.clustering.averaging._ba_utils import VALID_BA_METHODS
from aeon.distances import dtw_alignment_path, pairwise_distance


def _shifted_bumps(n_cases=8, n_timepoints=40):
    """Bumps at different positions, for which the plain mean is a poor average."""
    rng = np.random.default_rng(0)
    centres = np.linspace(14, 26, n_cases)[:, np.newaxis]
    X = np.exp(-((np.arange(n_timepoints) - centres) ** 2) / 10)
    return (X + rng.normal(0, 0.05, X.shape))[:, np.newaxis, :]


def _reference_dba(X, weights, window):
    """Weighted DBA as defined by Petitjean et al. (2011)."""
    barycenter, cost = X.mean(axis=0), np.inf
    while True:
        total, count, new_cost = np.zeros_like(barycenter), np.zeros(X.shape[2]), 0
        for x, weight in zip(X, weights):
            path, distance = dtw_alignment_path(x, barycenter, window=window)
            new_cost += weight * distance
            for i, j in path:
                total[:, j] += weight * x[:, i]
                count[j] += weight
        if cost - new_cost < 1e-5:
            return barycenter, new_cost
        barycenter, cost = total / count, new_cost


@pytest.mark.parametrize("first_weight", [1.0, 20.0])
@pytest.mark.parametrize("window", [None, 0.05, 0.1])
def test_petitjean_matches_reference_dba(window, first_weight):
    """Petitjean averaging is DBA, also with a window and with weights.

    DBA never increases the DTW cost, so it can only stop once it has converged.
    """
    X = _shifted_bumps()
    weights = np.ones(len(X))
    weights[0] = first_weight

    barycenter, cost = elastic_barycenter_average(
        X,
        distance="dtw",
        window=window,
        weights=weights,
        max_iters=100,
        return_cost=True,
    )
    expected_barycenter, expected_cost = _reference_dba(X, weights, window)

    np.testing.assert_allclose(barycenter, expected_barycenter)
    np.testing.assert_allclose(cost, expected_cost)


@pytest.mark.parametrize("method", VALID_BA_METHODS)
def test_weights_change_the_barycenter(method):
    """The average moves towards a series with a large weight.

    Moving towards one series increases the unweighted cost, which must not be a
    reason to reject the update.
    """
    X = _shifted_bumps()
    weights = np.ones(len(X))
    weights[0] = 10.0

    barycenter = elastic_barycenter_average(
        X, distance="twe", method=method, weights=weights, random_state=0
    )

    def weighted_cost(center):
        return np.sum(weights * pairwise_distance(X, center, method="twe").ravel())

    assert weighted_cost(barycenter) < 0.9 * weighted_cost(X.mean(axis=0))


@pytest.mark.parametrize("weights", [None, np.arange(1.0, 9.0)])
@pytest.mark.parametrize("method", VALID_BA_METHODS)
def test_returned_cost_is_the_cost_of_the_returned_barycenter(method, weights):
    """The cost and distances belong to the barycenter if the last update is undone."""
    X = _shifted_bumps()

    barycenter, distances, cost = elastic_barycenter_average(
        X,
        distance="msm",
        method=method,
        weights=weights,
        random_state=0,
        return_distances_to_center=True,
        return_cost=True,
    )

    expected = pairwise_distance(X, barycenter, method="msm").ravel()
    np.testing.assert_allclose(distances, expected)
    if weights is not None:
        expected = weights * expected
    np.testing.assert_allclose(cost, np.sum(expected))
