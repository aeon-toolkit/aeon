"""Tests for the OneClassSVM anomaly detector."""

import warnings

import numpy as np
import pytest
from sklearn.utils import check_random_state

from aeon.anomaly_detection.series.outlier_detection import OneClassSVM
from aeon.utils.windowing import reverse_windowing, sliding_windows


def test_one_class_svm_univariate():
    """Test OneClassSVM univariate output with default kernel."""
    rng = check_random_state(seed=2)
    series = rng.normal(size=(100,))
    series[50:58] -= 5

    ad = OneClassSVM(window_size=10)
    pred = ad.fit_predict(series, axis=0)

    assert pred.shape == (100,)
    assert pred.dtype == np.float64
    assert 50 <= np.argmax(pred) <= 58
    assert pred[50:58].mean() > pred[:40].mean()


def test_one_class_svm_multivariate():
    """Test OneClassSVM multivariate output with default kernel."""
    rng = check_random_state(seed=2)
    series = rng.normal(size=(100, 3))
    series[50:58, 0] -= 5
    series[87:90, 1] += 0.1

    ad = OneClassSVM(window_size=10)
    pred = ad.fit_predict(series, axis=0)

    assert pred.shape == (100,)
    assert pred.dtype == np.float64
    assert 50 <= np.argmax(pred) <= 58
    assert pred[50:58].mean() > pred[:40].mean()


def test_one_class_svm_score_polarity_semi_supervised():
    """Test that anomalies score higher than inliers in semi-supervised mode."""
    rng = check_random_state(seed=2)
    train = rng.normal(size=(100,))
    test = rng.normal(size=(100,))
    test[50:58] -= 5

    ad = OneClassSVM(window_size=10)
    ad.fit(train, axis=0)
    pred = ad.predict(test, axis=0)

    windows, padding = sliding_windows(test, window_size=10, stride=1, axis=0)
    expected = reverse_windowing(
        -ad.estimator_.score_samples(windows), 10, np.nanmean, 1, padding
    )
    expected = (expected - expected.min()) / (expected.max() - expected.min())
    np.testing.assert_allclose(pred, expected)

    sk_labels = ad.estimator_.predict(windows)
    assert np.any(sk_labels == -1) and np.any(sk_labels == 1)
    assert pred[50:58].mean() > pred[:40].mean()
    assert 50 <= np.argmax(pred) <= 58


def test_one_class_svm_constant_series():
    """Test that constant series returns finite zeros without warning."""
    series = np.ones(30, dtype=np.float64)
    ad = OneClassSVM(window_size=5)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pred = ad.fit_predict(series, axis=0)

    assert pred.shape == (30,)
    assert pred.dtype == np.float64
    np.testing.assert_array_equal(pred, np.zeros(30, dtype=np.float64))


def test_one_class_svm_incorrect_input():
    """Test OneClassSVM incorrect input."""
    rng = check_random_state(seed=2)
    series = rng.normal(size=(100,))

    with pytest.raises(ValueError, match="The window size must be at least 1"):
        ad = OneClassSVM(window_size=0)
        ad.fit_predict(series)
    with pytest.raises(ValueError, match="The stride must be at least 1"):
        ad = OneClassSVM(stride=0)
        ad.fit_predict(series)
