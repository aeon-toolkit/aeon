"""Test anomaly detection thresholding methods."""

import warnings

import numpy as np
import pytest

from aeon.benchmarking.metrics.anomaly_detection.thresholding import (
    percentile_threshold,
    sigma_threshold,
    top_k_points_threshold,
    top_k_ranges_threshold,
)

y_true = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0])
y_score = np.array([np.nan, 0.1, 0.9, 0.5, 0.6, 0.55, 0.2, 0.1, np.nan])


def test_percentile_thresholding():
    """Test percentile thresholding."""
    threshold = percentile_threshold(y_score, percentile=90)
    np.testing.assert_almost_equal(threshold, 0.72, decimal=2)


def test_top_k_points_thresholding():
    """Test top k points thresholding."""
    threshold = top_k_points_threshold(y_true, y_score, k=2)
    np.testing.assert_almost_equal(threshold, 0.56, decimal=2)
    assert np.sum(y_score >= threshold) == 2


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_top_k_points_thresholding_ignores_nan_scores(k):
    """NaN scores are not counted when finding the top k points."""
    scores = np.array([0.9, 0.8, 0.7, 0.1, np.nan, np.nan, np.nan, np.nan])
    labels = np.zeros(8, dtype=int)
    threshold = top_k_points_threshold(labels, scores, k=k)
    assert np.sum(scores >= threshold) == k
    # k from the ground truth
    labels[:k] = 1
    threshold = top_k_points_threshold(labels, scores)
    assert np.sum(scores >= threshold) == k


def test_top_k_points_thresholding_k_above_number_of_scored_points():
    """All scored points are flagged if k exceeds the number of non-NaN scores."""
    scores = np.array([0.9, 0.8, 0.7, 0.1, np.nan, np.nan, np.nan, np.nan])
    labels = np.zeros(8, dtype=int)
    for k in [5, 8]:
        assert top_k_points_threshold(labels, scores, k=k) == 0.1


@pytest.mark.parametrize("k", [-1, 9])
def test_top_k_points_thresholding_invalid_k(k):
    """A k below zero or above the number of points raises an error."""
    scores = np.array([0.9, 0.8, 0.7, 0.1, np.nan, np.nan, np.nan, np.nan])
    with pytest.raises(ValueError, match="k must be between 0 and 8"):
        top_k_points_threshold(np.zeros(8, dtype=int), scores, k=k)


def test_top_k_ranges_thresholding():
    """Test top k ranges thresholding."""
    threshold = top_k_ranges_threshold(y_true, y_score, k=2)
    np.testing.assert_almost_equal(threshold, 0.60, decimal=2)


@pytest.mark.parametrize("scores", [[2.0, np.nan, 2.0], [3.0, np.nan, 2.0]])
def test_top_k_ranges_thresholding_with_missing_score(scores):
    """A missing score can separate ranges at the lowest numeric threshold."""
    scores = np.array(scores)
    labels = np.array([1, 0, 1])
    threshold = top_k_ranges_threshold(labels, scores)
    assert threshold == 2.0
    np.testing.assert_array_equal(scores >= threshold, labels.astype(bool))


def test_top_k_ranges_thresholding_not_reachable():
    """Test top k ranges thresholding when no threshold gives k ranges."""
    # increasing scores always give a single range
    y_true_two = np.array([1, 0, 0, 1, 0, 0])
    with pytest.warns(UserWarning, match="No threshold gives at least 2"):
        threshold = top_k_ranges_threshold(y_true_two, np.arange(6, dtype=float))
    assert isinstance(threshold, float)
    np.testing.assert_almost_equal(threshold, 1.0)
    # constant scores
    with pytest.warns(UserWarning, match="No threshold gives at least 2"):
        threshold = top_k_ranges_threshold(y_true_two, np.full(6, 0.3))
    np.testing.assert_almost_equal(threshold, 0.3)
    # no scored points
    with pytest.warns(UserWarning, match="No threshold gives at least 2"):
        threshold = top_k_ranges_threshold(y_true_two, np.full(6, np.nan))
    assert np.isnan(threshold)
    # k larger than the number of points
    with pytest.warns(UserWarning, match="No threshold gives at least 20"):
        top_k_ranges_threshold(y_true_two, np.array([1.0, 0, 1, 0, 1, 0]), k=20)
    # constant scores still give one range, so k=1 is reached without a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        threshold = top_k_ranges_threshold(y_true_two, np.full(6, 0.3), k=1)
    np.testing.assert_almost_equal(threshold, 0.3)


def test_sigma_thresholding():
    """Test sigma thresholding."""
    threshold = sigma_threshold(y_score, factor=1)
    np.testing.assert_almost_equal(threshold, 0.70, decimal=2)
