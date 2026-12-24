"""Tests for the PULSAR classifier."""

import warnings

import numpy as np
import pytest

from aeon.classification.interval_based import PULSARClassifier
from aeon.datasets import load_gunpoint
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies

pytestmark = pytest.mark.skipif(
    not _check_soft_dependencies("statsmodels", severity="none"),
    reason="skip test if required soft dependency not available",
)

SMALL_PARAMS = {
    "representations": ["original", "derivative"],
    "interval_lengths": [7],
    "max_dilation": 2,
    "depth": 2,
    "n_estimators": 10,
    "random_state": 0,
}


@pytest.mark.parametrize("estimators", ["both", "extra_trees", "ridge"])
@pytest.mark.parametrize("n_cases", [10, 30])
def test_pulsar_classifier(estimators, n_cases):
    """Labels and probabilities, with and without cross-validated calibration.

    With 10 cases the smallest class has fewer than 5 cases, which uses the
    calibration on the training cases; with 30 cases 5-fold calibration is used.
    """
    X, y = make_example_3d_numpy(
        n_cases=n_cases, n_timepoints=40, n_labels=3, random_state=0
    )
    y = np.array(["low", "mid", "high"])[y]
    clf = PULSARClassifier(estimators=estimators, **SMALL_PARAMS)
    clf.fit(X, y)

    proba = clf.predict_proba(X)
    assert proba.shape == (n_cases, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert set(clf.predict(X)) <= set(y)
    np.testing.assert_array_equal(
        clf.predict(X), clf.classes_[np.argmax(proba, axis=1)]
    )
    assert len(clf.estimators_) == (2 if estimators == "both" else 1)


@pytest.mark.parametrize(
    "class_counts", [(4, 4), (2, 2), (1, 1, 1), (1, 6), (4, 5), (5, 5)]
)
def test_pulsar_classifier_small_classes(class_counts):
    """Calibration works, without warnings, for any number of cases per class."""
    n_classes = len(class_counts)
    y = np.repeat(np.arange(n_classes), class_counts)
    rng = np.random.RandomState(0)
    X = rng.normal(size=(len(y), 1, 30)) + 3 * y[:, None, None]
    clf = PULSARClassifier(**SMALL_PARAMS)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*n_splits.*")
        clf.fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(y), n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_pulsar_classifier_z_normalised_float32():
    """Rounding error in the test data does not change the predictions.

    The sum of a z-normalised series, the first value of the periodogram, is only
    rounding error, which depends on the data type.
    """
    X_train, y_train = load_gunpoint(split="train")
    X_test = load_gunpoint(split="test")[0][:20]
    X_train, X_test = (
        (X - X.mean(axis=-1, keepdims=True)) / X.std(axis=-1, keepdims=True)
        for X in (X_train, X_test)
    )
    params = {**SMALL_PARAMS, "representations": ["periodogram"]}
    clf = PULSARClassifier(estimators="ridge", **params).fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    proba_float32 = clf.predict_proba(X_test.astype(np.float32))
    np.testing.assert_allclose(proba_float32, proba, atol=0.01)


def test_pulsar_classifier_invalid_estimators():
    """An unknown estimators value raises a ValueError."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=0)
    with pytest.raises(ValueError, match="estimators"):
        PULSARClassifier(estimators="svm").fit(X, y)
