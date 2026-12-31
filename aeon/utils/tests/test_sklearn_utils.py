"""Tests for the private helpers in aeon.utils.sklearn."""

import numpy as np
import pytest

from aeon.classification.sklearn import RotationForestClassifier
from aeon.regression.sklearn import RotationForestRegressor
from aeon.utils.sklearn import (
    _check_sklearn_X,
    _replace_float32_nonfinite,
    _reset_sklearn_estimator,
)


def test_replace_float32_nonfinite():
    """Test replacing NaN, inf and float32 overflow."""
    f32_max = float(np.finfo(np.float32).max)
    X = np.array([1.5, f32_max, 1e39, -1e300, np.inf, np.nan])

    np.testing.assert_array_equal(
        _replace_float32_nonfinite(X.copy(), 0.0), [1.5, f32_max, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        _replace_float32_nonfinite(X.copy(), np.nan),
        [1.5, f32_max, np.nan, np.nan, np.nan, np.nan],
    )


def test_reset_sklearn_estimator():
    """Test the reset only keeps init attributes and sklearn's own state."""
    # verbose is set in init, but is not a parameter of the regressor
    reg = RotationForestRegressor(n_estimators=3)
    expected = {**vars(reg), "_metadata_request": "request"}

    reg._metadata_request = "request"
    reg.estimators_ = []
    reg._is_fitted = True
    _reset_sklearn_estimator(reg)

    assert vars(reg) == expected


@pytest.mark.parametrize(
    "estimator, task",
    [
        (RotationForestClassifier(), "classifier"),
        (RotationForestRegressor(), "regressor"),
    ],
)
def test_check_sklearn_X(estimator, task):
    """Test univariate 3D input is squeezed and other non-2D input is rejected."""
    X = np.random.random((10, 1, 12))
    np.testing.assert_array_equal(_check_sklearn_X(estimator, X), X[:, 0])

    for invalid in (np.random.random((10, 4, 12)), [[1, 2, 3], [4, 5], [6, 7, 8]]):
        with pytest.raises(ValueError, match=f"not a time series {task}"):
            _check_sklearn_X(estimator, invalid)
