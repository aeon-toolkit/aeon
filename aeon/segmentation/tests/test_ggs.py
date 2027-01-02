"""Tests for _ggs module."""

from copy import deepcopy

import numpy as np
import pytest

from aeon.segmentation import GreedyGaussianSegmenter
from aeon.segmentation._ggs import _GGS
from aeon.testing.utils.deep_equals import deep_equals


@pytest.fixture
def univariate_mean_shift():
    """Generate simple mean shift time series."""
    x = np.concatenate(tuple(np.ones(5) * i**2 for i in range(4)))
    return x[:, np.newaxis]


@pytest.fixture
def multivariate_mean_shift():
    """Generate simple multivariate mean shift time series."""
    x = np.concatenate(tuple(np.ones(5) * i**2 for i in range(4)))
    return np.vstack((x, x.max() - x)).T


@pytest.fixture
def multivariate_mean_shift_long():
    """Generate a longer multivariate series with clear mean shifts."""
    rng = np.random.RandomState(0)
    return np.vstack(
        [
            np.concatenate(
                [rng.randn(50), rng.randn(50) + 5, rng.randn(50), rng.randn(50) + 5]
            ),
            np.concatenate(
                [rng.randn(50) + 3, rng.randn(50), rng.randn(50) + 3, rng.randn(50)]
            ),
        ]
    ).T


def test_GGS_find_change_points(univariate_mean_shift):
    """Test the _GGS core estimator."""
    ggs = _GGS(k_max=10, lamb=1.0)
    pred = ggs.find_change_points(univariate_mean_shift)
    assert isinstance(pred, list)
    assert len(pred) == 5


def test_GreedyGaussianSegmentation(univariate_mean_shift):
    """Test the GreedyGaussianSegmentation."""
    ggs = GreedyGaussianSegmenter(k_max=5, lamb=0.5)
    assert ggs.get_params() == {
        "k_max": 5,
        "lamb": 0.5,
        "verbose": False,
        "max_shuffles": 250,
        "random_state": None,
    }


def test_ggs_fit_is_empty():
    """Test that GreedyGaussianSegmenter does not implement redundant _fit."""
    # Ensure _fit was removed from the class
    assert "_fit" not in GreedyGaussianSegmenter.__dict__

    # Ensure the tag is correctly True
    assert GreedyGaussianSegmenter.get_class_tag("fit_is_empty") is True

    # Ensure calling .fit() works without error
    X = np.random.RandomState(0).randn(30, 2)
    ggs = GreedyGaussianSegmenter(k_max=2, max_shuffles=5)
    result = ggs.fit(X, axis=0)
    assert result is ggs


def test_GreedyGaussianSegmenter_predict_does_not_change_state(
    multivariate_mean_shift_long,
):
    """Test predict does not mutate the inner _GGS object.

    Regression test for #3823: predict-type methods must not change the
    estimator's attributes, including a supplied RandomState.
    """
    ggs = GreedyGaussianSegmenter(
        k_max=3, lamb=0.5, max_shuffles=5, random_state=np.random.RandomState(1)
    ).fit(multivariate_mean_shift_long, axis=0)

    state_before = deepcopy(ggs.__dict__)
    random_state_before = ggs.random_state.get_state()
    labels_first = ggs.predict(multivariate_mean_shift_long, axis=0)
    labels_second = ggs.predict(multivariate_mean_shift_long, axis=0)

    # deep_equals cannot compare RandomState objects, so check it separately:
    # predict must not advance the supplied generator
    assert deep_equals(
        {k: v for k, v in state_before.items() if k != "random_state"},
        {k: v for k, v in ggs.__dict__.items() if k != "random_state"},
    )
    random_state_after = ggs.random_state.get_state()
    assert random_state_after[0] == random_state_before[0]
    assert np.array_equal(random_state_after[1], random_state_before[1])
    assert random_state_after[2:] == random_state_before[2:]
    # repeated calls give the same segmentation
    assert np.array_equal(labels_first, labels_second)


def test_GreedyGaussianSegmenter_set_params_reaches_algorithm(
    multivariate_mean_shift_long,
):
    """Test set_params updates the parameters used for segmentation.

    Regression test for #3823: the _GGS work object was built in __init__,
    so set_params never reached the algorithm actually used.
    """
    k_max = 5
    ggs = GreedyGaussianSegmenter(
        k_max=k_max, lamb=0.5, max_shuffles=5, random_state=1
    ).fit(multivariate_mean_shift_long, axis=0)
    labels_before = ggs.predict(multivariate_mean_shift_long, axis=0)

    k_max = 1
    ggs.set_params(k_max=k_max)
    labels_after = ggs.predict(multivariate_mean_shift_long, axis=0)

    # fewer change points allowed -> strictly fewer segments, and at most
    # k_max change points means at most k_max + 1 segments
    assert len(np.unique(labels_after)) < len(np.unique(labels_before))
    assert len(np.unique(labels_after)) <= k_max + 1


@pytest.mark.parametrize("n_channels", [1, 2, 3, 5])
def test_GGS_add_new_change_point_matches_brute_force(n_channels):
    """Test add_new_change_point matches brute-force log_likelihood.

    Regression test for #4237: mu_left was initialized as data[0, :] / n,
    corrupting left-segment mean and covariance estimates for multivariate
    data (n > 1), especially with non-zero means.
    """
    data = np.random.default_rng(0).normal(loc=10.0, size=(12, n_channels))
    ggs = _GGS(k_max=2, lamb=1.0)

    index, gain = ggs.add_new_change_point(data)

    orig_ll = ggs.log_likelihood(data)
    best_index, best_ll = 0, orig_ll
    for i in range(2, data.shape[0] - 1):
        ll = ggs.log_likelihood(data[:i]) + ggs.log_likelihood(data[i:])
        if ll < best_ll:
            best_index, best_ll = i, ll

    assert index == best_index
    assert np.isclose(gain, best_ll - orig_ll)


def test_GreedyGaussianSegmenter_multivariate_mean_shift():
    """Test GreedyGaussianSegmenter detects a multivariate mean shift."""
    rng = np.random.default_rng(0)
    X = np.vstack(
        [
            rng.normal(loc=10.0, scale=0.5, size=(15, 3)),
            rng.normal(loc=15.0, scale=0.5, size=(15, 3)),
        ]
    )
    ggs = GreedyGaussianSegmenter(k_max=1, lamb=1.0, random_state=0)
    labels = ggs.fit_predict(X, axis=0)

    assert np.array_equal(labels, np.repeat([0, 1], 15))
