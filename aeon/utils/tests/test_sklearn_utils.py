"""Tests for the private helpers in aeon.utils.sklearn."""

import numpy as np
import pytest

from aeon.utils.sklearn import _check_replace_nan, _replace_float32_nonfinite

F32_MAX = float(np.finfo(np.float32).max)


def _example():
    # rounds down to the float32 maximum when cast, so it is finite
    rounds_to_max = np.nextafter(F32_MAX, np.inf)
    return np.array(
        [
            [1.5, -2.0, F32_MAX, -F32_MAX, rounds_to_max],
            [1e39, -1e39, 1e300, np.inf, -np.inf],
            [np.nan, 0.0, 3.0, 1e38, -1e-300],
        ]
    )


@pytest.mark.parametrize("replace_nan", [0, 0.0, -1.5])
def test_replace_float32_nonfinite_number(replace_nan):
    """Test that NaN, inf and float32 overflow are replaced by a number."""
    X = _example()
    expected = X.copy()
    expected[1] = replace_nan
    expected[2, 0] = replace_nan

    Xt = _replace_float32_nonfinite(X, replace_nan)

    assert Xt is X
    np.testing.assert_array_equal(Xt, expected)
    assert np.isfinite(Xt.astype(np.float32)).all()


def test_replace_float32_nonfinite_nan():
    """Test that inf and float32 overflow are replaced by NaN."""
    X = _example()
    expected = X.copy()
    expected[1] = np.nan

    Xt = _replace_float32_nonfinite(X, "NaN")

    assert Xt is X
    np.testing.assert_array_equal(Xt, expected)
    assert np.isfinite(Xt.astype(np.float32)[~np.isnan(Xt)]).all()


def test_replace_float32_nonfinite_none():
    """Test that None leaves the array unchanged."""
    X = _example()
    expected = X.copy()

    np.testing.assert_array_equal(_replace_float32_nonfinite(X, None), expected)


@pytest.mark.parametrize("replace_nan", [0, "nan", None])
def test_replace_float32_nonfinite_no_change(replace_nan):
    """Test that a finite array within float32 range is returned unchanged."""
    X = np.random.default_rng(0).normal(size=(5, 4)) * 1e30
    expected = X.copy()

    np.testing.assert_array_equal(_replace_float32_nonfinite(X, replace_nan), expected)


@pytest.mark.parametrize("replace_nan", ["zero", True, [0]])
def test_check_replace_nan_invalid(replace_nan):
    """Test that invalid replace_nan values raise an error."""
    with pytest.raises(ValueError, match="replace_nan must be"):
        _check_replace_nan(replace_nan)
