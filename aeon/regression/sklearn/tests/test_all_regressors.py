"""Unit tests for sklearn regressors."""

__maintainer__ = ["MatthewMiddlehurst"]

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks
from sklearn.utils.validation import check_is_fitted

from aeon.regression.sklearn import RotationForestRegressor
from aeon.testing.data_generation import make_example_2d_numpy_collection

ESTIMATORS = [RotationForestRegressor(n_estimators=3)]


@parametrize_with_checks(ESTIMATORS)
def test_sklearn_compatible_estimator(estimator, check):
    """Test that sklearn estimators adhere to sklearn conventions."""
    check(estimator)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_failed_refit_clears_fitted_state(estimator):
    """Test that a failed fit does not leave the previous model behind."""
    X, y = make_example_2d_numpy_collection(
        n_cases=10, regression_target=True, random_state=0
    )
    estimator = clone(estimator).fit(X, y)

    with pytest.raises(ValueError):
        estimator.fit(np.ones_like(X), y)
    with pytest.raises(NotFittedError):
        check_is_fitted(estimator)
    with pytest.raises(NotFittedError):
        estimator.predict(X)
