"""Tests for the private helpers in aeon.utils.sklearn."""

import numpy as np

from aeon.utils.sklearn import _float32_overflow_to_nan


def test_float32_overflow_to_nan():
    """Test that only values which overflow a float32 cast are set to NaN."""
    f32_max = float(np.finfo(np.float32).max)
    # rounds down to the float32 maximum when cast, so it is kept
    rounds_to_max = np.nextafter(f32_max, np.inf)
    X = np.array(
        [
            [1.5, -2.0, f32_max, -f32_max, rounds_to_max],
            [1e39, -1e39, 1e300, np.inf, -np.inf],
            [np.nan, 0.0, 3.0, 1e38, -1e-300],
        ]
    )
    expected = X.copy()
    expected[1] = np.nan

    Xt = _float32_overflow_to_nan(X)

    assert Xt is X
    np.testing.assert_array_equal(Xt, expected)
    assert np.isfinite(Xt.astype(np.float32)[~np.isnan(Xt)]).all()


def test_float32_overflow_to_nan_no_change():
    """Test that an array within float32 range is returned unchanged."""
    X = np.random.default_rng(0).normal(size=(5, 4)) * 1e30
    X[0, 0] = np.nan
    expected = X.copy()

    np.testing.assert_array_equal(_float32_overflow_to_nan(X), expected)
