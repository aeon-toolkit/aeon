"""Test segmentation metrics."""

import numpy as np
import pytest

from aeon.benchmarking.metrics.segmentation import (
    count_error,
    hausdorff_error,
    prediction_ratio,
)


@pytest.fixture
def exact_match():
    """Change points with exact match."""
    change_points = list(range(5))
    return change_points, change_points


@pytest.fixture
def different_lengths():
    """Change points with different lengths."""
    return list(range(5)), list(range(10))


def test_count_error_exact(exact_match):
    """Test metric."""
    cp_true, cp_pred = exact_match
    assert count_error(cp_true, cp_pred) == 0.0


def test_hausdorff_error_exact(exact_match):
    """Test metric."""
    cp_true, cp_pred = exact_match
    assert hausdorff_error(cp_true, cp_pred) == 0.0


def test_prediction_ratio_exact(exact_match):
    """Test metric."""
    cp_true, cp_pred = exact_match
    assert prediction_ratio(cp_true, cp_pred) == 1.0


def test_count_error(different_lengths):
    """Test metric."""
    cp_true, cp_pred = different_lengths
    assert count_error(cp_true, cp_pred) == 5.0


def test_hausdorff_error(different_lengths):
    """Test metric."""
    cp_true, cp_pred = different_lengths
    assert hausdorff_error(cp_true, cp_pred) == 5.0


def test_prediction_ratio(different_lengths):
    """Test metric."""
    cp_true, cp_pred = different_lengths
    assert prediction_ratio(cp_true, cp_pred) == 2.0


def test_empty_predicted_change_points():
    """Test count metrics when no change points are predicted."""
    assert count_error(np.array([50]), np.array([])) == 1
    assert prediction_ratio(np.array([50]), np.array([])) == 0.0


def test_count_error_empty_true_change_points():
    """Test count_error when there are no true change points."""
    assert count_error(np.array([]), np.array([50])) == 1
    assert count_error(np.array([]), np.array([])) == 0


def test_prediction_ratio_empty_true_change_points():
    """Test prediction_ratio raises when there are no true change points."""
    with pytest.raises(ValueError, match="no true change points"):
        prediction_ratio(np.array([]), np.array([50]))
    with pytest.raises(ValueError, match="no true change points"):
        prediction_ratio(np.array([]), np.array([]))


@pytest.mark.parametrize("metric", [count_error, prediction_ratio])
def test_scalar_change_points_rejected(metric):
    """Test count metrics reject scalar inputs."""
    with pytest.raises(TypeError, match="scalar"):
        metric(5, np.array([50]))
    with pytest.raises(TypeError, match="scalar"):
        metric(np.array([50]), 5)
