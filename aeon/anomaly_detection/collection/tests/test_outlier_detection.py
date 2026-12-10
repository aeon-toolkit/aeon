"""Tests for the OutlierDetectionAdapter."""

import numpy as np
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

from aeon.anomaly_detection.collection import OutlierDetectionAdapter


def test_outlier_detection_adapter_binary_labels():
    """Test OutlierDetectionAdapter maps outliers to 1 and inliers to 0."""
    rng = np.random.default_rng(0)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(50, 20))
    X_test = np.vstack(
        [
            rng.normal(loc=0.0, scale=1.0, size=(5, 20)),
            np.full((2, 20), 100.0),
        ]
    )

    detector = OutlierDetectionAdapter(
        IsolationForest(contamination=0.01, random_state=0)
    )
    detector.fit(X_train)
    pred = detector.predict(X_test)

    assert np.array_equal(pred, np.array([0, 0, 0, 0, 0, 1, 1]))
    assert np.issubdtype(pred.dtype, np.integer)


def test_outlier_detection_adapter_fit_predict():
    """Test OutlierDetectionAdapter fit_predict maps outliers to 1 and inliers to 0."""
    rng = np.random.default_rng(0)
    X = np.vstack(
        [
            rng.normal(loc=0.0, scale=1.0, size=(30, 20)),
            np.full((2, 20), 100.0),
        ]
    )

    detector = OutlierDetectionAdapter(
        IsolationForest(contamination=2 / 32, random_state=0)
    )
    pred = detector.fit_predict(X)

    assert pred.shape == (32,)
    assert np.array_equal(pred[-2:], np.array([1, 1]))
    assert np.all(pred[:-2] == 0)


def test_outlier_detection_adapter_invalid_detector():
    """Test OutlierDetectionAdapter raises ValueError for non-OutlierMixin detector."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 5))

    detector = OutlierDetectionAdapter(LogisticRegression())
    with pytest.raises(ValueError, match="OutlierMixin"):
        detector.fit(X)
