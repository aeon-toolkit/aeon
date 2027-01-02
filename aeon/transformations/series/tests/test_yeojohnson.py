"""Tests for YeoJohnsonTransformer."""

__maintainer__ = []
__all__ = []

import numpy as np
import pytest
from scipy.stats import yeojohnson, yeojohnson_llf

from aeon.datasets import load_airline
from aeon.transformations.series import YeoJohnsonTransformer


def test_yeojohnson_against_scipy():
    """Test YeoJohnsonTransformer against scipy implementation."""
    y = load_airline()

    t = YeoJohnsonTransformer()
    actual = t.fit_transform(y)

    excepted, expected_lambda = yeojohnson(y)
    np.testing.assert_almost_equal(actual, excepted, decimal=12)
    assert t._lambda == expected_lambda


@pytest.mark.parametrize("dtype", [np.float64, np.int64])
@pytest.mark.parametrize("lmbda", [0.0, 0.5, 2.0])
def test_yeojohnson_supplied_lambda_against_scipy(lmbda, dtype):
    """Supplied lambdas match SciPy for positive and negative observations."""
    y = np.array([-3, -1, 0, 1, 3], dtype=dtype)

    actual = YeoJohnsonTransformer(lmbda=lmbda).fit_transform(y)
    expected = yeojohnson(y.astype(np.float64), lmbda=lmbda)

    np.testing.assert_allclose(actual.squeeze(), expected)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("bounds", [(-1, 0), (0, 1), (1.5, 2.0), (-5, 5)])
def test_yeojohnson_bounds(bounds, sign):
    """The fitted lambda is the most likely value inside the bounds."""
    y = sign * np.exp(np.random.default_rng(0).normal(size=100))

    lmbda = YeoJohnsonTransformer(bounds=bounds).fit(y)._lambda

    assert bounds[0] <= lmbda <= bounds[1]
    grid = np.linspace(*bounds, 201)
    best = max(yeojohnson_llf(value, y) for value in grid)
    assert yeojohnson_llf(lmbda, y) >= best - 1e-3


@pytest.mark.parametrize("bounds", [(0,), (0, 1, 2), 1])
def test_yeojohnson_invalid_bounds(bounds):
    """Bounds must be a lower and an upper value."""
    with pytest.raises(ValueError, match="`bounds` must be a tuple of length 2"):
        YeoJohnsonTransformer(bounds=bounds).fit(np.arange(10.0))
