"""Tests for the private helpers in aeon.utils.sklearn."""

import numpy as np

from aeon.utils.sklearn import _replace_float32_nonfinite


def test_replace_float32_nonfinite():
    """Test replacing NaN, inf and float32 overflow."""
    f32_max = float(np.finfo(np.float32).max)
    X = np.array([1.5, f32_max, 1e39, -1e300, np.inf, np.nan])

    np.testing.assert_array_equal(
        _replace_float32_nonfinite(X.copy(), 0), [1.5, f32_max, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        _replace_float32_nonfinite(X.copy(), "nan"),
        [1.5, f32_max, np.nan, np.nan, np.nan, np.nan],
    )
    np.testing.assert_array_equal(_replace_float32_nonfinite(X.copy(), None), X)
