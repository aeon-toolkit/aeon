"""Tests for the BaseRotationForest class."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from aeon.base._estimators.sklearn._validation import _check_sklearn_X
from aeon.classification.sklearn import RotationForestClassifier
from aeon.regression.sklearn import RotationForestRegressor
from aeon.testing.data_generation import make_example_2d_numpy_collection

n_cases = 10
n_channels = 4
n_timepoints = 12


def _example_data(cls):
    return make_example_2d_numpy_collection(
        n_cases=n_cases,
        n_timepoints=n_timepoints,
        regression_target=cls is RotationForestRegressor,
        random_state=0,
    )


@pytest.mark.parametrize("cls", [RotationForestClassifier, RotationForestRegressor])
def test_rotf_input(cls):
    """Test RotF rejects unsupported input shapes and degenerate data."""
    rotf = cls()

    # a univariate 3d array is squeezed to 2d
    X = _check_sklearn_X(rotf, np.random.random((n_cases, 1, n_timepoints)))
    assert X.shape == (n_cases, n_timepoints)

    # multivariate 3d and ragged inputs are rejected
    with pytest.raises(ValueError, match="not a time series"):
        _check_sklearn_X(rotf, np.random.random((n_cases, n_channels, n_timepoints)))
    with pytest.raises(ValueError, match="not a time series"):
        _check_sklearn_X(rotf, [[1, 2, 3], [4, 5], [6, 7, 8]])

    # constant attributes leave nothing to fit on
    X_constant = np.zeros((n_cases, n_timepoints))
    y = np.zeros(n_cases)
    y[: n_cases // 2] = 1

    with pytest.raises(ValueError, match="same value"):
        rotf.fit_predict(X_constant, y)


@pytest.mark.parametrize(
    "cls,base_estimator,default_criterion",
    [
        (
            RotationForestClassifier,
            DecisionTreeClassifier(criterion="gini", max_depth=3),
            "entropy",
        ),
        (
            RotationForestRegressor,
            DecisionTreeRegressor(criterion="absolute_error", max_depth=3),
            "squared_error",
        ),
    ],
)
def test_rotf_base_estimator_configuration(cls, base_estimator, default_criterion):
    """A configured base_estimator reaches every member; defaults are unchanged."""
    X, y = _example_data(cls)
    n_estimators = 3

    rotf = cls(
        n_estimators=n_estimators,
        base_estimator=base_estimator,
        random_state=0,
    )
    rotf.fit(X, y)

    assert len(rotf.estimators_) == n_estimators
    for tree in rotf.estimators_:
        assert tree.criterion == base_estimator.criterion
        assert tree.max_depth == base_estimator.max_depth

    default = cls(n_estimators=n_estimators, random_state=0)
    default.fit(X, y)
    assert default.estimators_[0].criterion == default_criterion
    assert default.estimators_[0].max_depth is None
