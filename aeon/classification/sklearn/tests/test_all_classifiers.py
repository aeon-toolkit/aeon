"""Unit tests for sklearn classifiers."""

__maintainer__ = []

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks

from aeon.classification.sklearn import (
    ContinuousIntervalTree,
    PrevalidatedRidgeClassifier,
    RotationForestClassifier,
)
from aeon.testing.data_generation import make_example_2d_numpy_collection


@parametrize_with_checks(
    [
        RotationForestClassifier(n_estimators=3),
        PrevalidatedRidgeClassifier(),
        ContinuousIntervalTree(),
    ]
)
def test_sklearn_compatible_estimator(estimator, check):
    """Test that sklearn estimators adhere to sklearn conventions."""
    try:
        check(estimator)
    except AssertionError as error:
        # ContinuousIntervalTree can handle NaN values
        if not isinstance(
            estimator, ContinuousIntervalTree
        ) or "check for NaN and inf" not in str(error):
            raise error


@pytest.mark.parametrize(
    "estimator",
    [
        RotationForestClassifier(n_estimators=3),
        PrevalidatedRidgeClassifier(),
        ContinuousIntervalTree(),
    ],
)
def test_refit_clears_fitted_state(estimator):
    """Test that nothing from a previous fit is kept when fitting again."""
    X, y = make_example_2d_numpy_collection(n_cases=10, random_state=0)
    y_single = np.zeros(len(y))
    expected = clone(estimator).fit(X, y_single)

    estimator = clone(estimator).fit(X, y)
    estimator.fit(X, y_single)
    assert vars(estimator).keys() == vars(expected).keys()

    # a failed fit should not leave the previous model behind
    estimator.fit(X, y)
    with pytest.raises(ValueError):
        estimator.fit(np.full_like(X, np.inf), y)
    with pytest.raises(NotFittedError):
        estimator.predict(X)
