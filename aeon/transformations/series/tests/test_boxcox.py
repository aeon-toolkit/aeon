"""Tests for BoxCoxTransformer."""

import numpy as np
import pytest
from scipy.stats import boxcox

from aeon.datasets import load_airline
from aeon.transformations.series._boxcox import BoxCoxTransformer


def test_boxcox_against_scipy():
    """Test BoxCoxTransformer against scipy implementation."""
    y = load_airline()

    t = BoxCoxTransformer()
    actual = t.fit_transform(y)

    excepted, expected_lambda = boxcox(y)

    np.testing.assert_array_equal(actual, excepted)
    assert t.lambda_ == expected_lambda


@pytest.mark.parametrize("bounds", [(0, 1), (-1, 0), (-1, 2)])
@pytest.mark.parametrize(
    "method, sp", [("mle", None), ("pearsonr", None), ("guerrero", 5)]
)
def test_lambda_bounds(bounds, method, sp):
    """Test lambda bounds for BoxCox."""
    y = load_airline()
    t = BoxCoxTransformer(bounds=bounds, method=method, sp=sp)
    t.fit(y)
    assert bounds[0] < t.lambda_ < bounds[1]


@pytest.mark.parametrize(
    "bounds, r_lambda",
    [
        ((0, 1), 6.61069613518961e-05),
        ((-1, 0), -0.156975034727656),
        ((-1, 2), -0.156981228426408),
    ],
)
def test_guerrero_against_r_implementation(bounds, r_lambda):
    """Test BoxCoxTransformer against forecast guerrero method.

    Testing lambda values estimated by the R implementation of the Guerrero method
    https://github.com/robjhyndman/forecast/blob/master/R/guerrero.R
    against the guerrero method in _BoxCoxTransformer.
    R code to generate the hardcoded value for bounds=(-1, 2) used in the test
    ('Airline.csv' contains the data from 'load_airline()'):
        airline_file <- read.csv(file = 'Airline.csv')[,c('Passengers')]
        airline.ts <- ts(airline_file)
        guerrero(airline.ts, lower=-1, upper=2, nonseasonal.length = 20)
    Output:
        -0.156981228426408
    """
    y = load_airline()
    t = BoxCoxTransformer(bounds=bounds, method="guerrero", sp=20)
    t.fit(y)
    np.testing.assert_almost_equal(t.lambda_, r_lambda, decimal=4)


def test_boxcox_inverse_transform_roundtrip():
    """Test fitted Box-Cox transform is numerically invertible on positive data."""
    y = load_airline()
    t = BoxCoxTransformer()
    Xt = t.fit_transform(y)
    Xinv = t.inverse_transform(Xt)
    np.testing.assert_allclose(
        np.asarray(Xinv).squeeze(), np.asarray(y).squeeze(), rtol=1e-8
    )


@pytest.mark.parametrize("method", ["bogus", "all"])
def test_boxcox_invalid_method_raises(method):
    """Test fitting rejects methods that do not give a single lambda."""
    y = load_airline()
    t = BoxCoxTransformer(method=method)
    with pytest.raises(ValueError, match="not recognized"):
        t.fit(y)


def test_boxcox_guerrero_invalid_sp_raises():
    """Test Guerrero lambda estimation requires seasonal periodicity >= 2."""
    y = load_airline()
    t = BoxCoxTransformer(method="guerrero", sp=1)
    with pytest.raises(ValueError, match="seasonal periodicity"):
        t.fit(y)


def test_boxcox_invalid_bounds_raises():
    """Fitting rejects bounds that are not a lower-upper pair."""
    with pytest.raises(ValueError, match="tuple of length 2"):
        BoxCoxTransformer(bounds=(1, 2, 3)).fit(load_airline())


@pytest.mark.parametrize("method", ["mle", "pearsonr", "guerrero"])
def test_boxcox_constant_series_raises(method):
    """Test BoxCoxTransformer raises a clear error on a constant series."""
    t = BoxCoxTransformer(method=method, sp=4 if method == "guerrero" else None)
    with pytest.raises(ValueError, match="constant series"):
        t.fit(np.ones(50))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_boxcox_dtype(dtype):
    """Test BoxCoxTransformer preserves float32 and returns float64 otherwise."""
    X = np.arange(1, 31, dtype=dtype).reshape(1, 30)
    t = BoxCoxTransformer()
    Xt = t.fit_transform(X)
    Xinv = t.inverse_transform(Xt)
    expected_dtype = np.float32 if dtype == np.float32 else np.float64
    assert Xt.dtype == expected_dtype
    assert Xinv.dtype == expected_dtype
