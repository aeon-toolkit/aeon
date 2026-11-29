"""Test for incorrect input for ARCoefficientTransformer transformer."""

import numpy as np
import pytest

from aeon.transformations.collection import AutocorrelationFunctionTransformer


def test_acf():
    """Test ACF Transformer exceptions."""
    X = np.random.random((2, 1, 10))
    acf = AutocorrelationFunctionTransformer(n_lags=100)
    with pytest.raises(ValueError, match=r"must be smaller than n_timepoints - 1"):
        acf.fit_transform(X)


def test_acf_default_n_lags():
    """Test the default n_lags=None resolves to an integer n_timepoints // 4."""
    X = np.random.random((4, 2, 20))
    default = AutocorrelationFunctionTransformer().fit_transform(X)
    # default lags = n_timepoints / 4 = 5
    assert default.shape == (4, 2, 5)
    explicit = AutocorrelationFunctionTransformer(n_lags=5).fit_transform(X)
    np.testing.assert_allclose(default, explicit)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_acf_output_dtype(dtype):
    """Preserve floating precision and promote integer correlations to floats."""
    X = np.random.default_rng(42).integers(-5, 6, size=(3, 2, 20)).astype(dtype)
    acf = AutocorrelationFunctionTransformer(n_lags=4)
    result = acf.fit_transform(X)
    expected_dtype = np.float32 if dtype == np.float32 else np.float64

    assert result.dtype == expected_dtype
    assert result.shape == (3, 2, 4)
    expected = np.empty(result.shape)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            series = X[i, j].astype(np.float64)
            for lag in range(1, 5):
                expected[i, j, lag - 1] = np.corrcoef(series[:-lag], series[lag:])[0, 1]
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_acf_constant_series_dtype(dtype):
    """Constant series retain the existing unit-correlation result."""
    X = np.ones((2, 2, 12), dtype=dtype)
    result = AutocorrelationFunctionTransformer(n_lags=3).fit_transform(X)

    assert result.dtype == (np.float32 if dtype == np.float32 else np.float64)
    np.testing.assert_array_equal(result, np.ones((2, 2, 3)))
