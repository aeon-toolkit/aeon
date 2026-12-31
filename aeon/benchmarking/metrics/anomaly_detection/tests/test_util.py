"""Tests for anomaly detection metric utility functions."""

import numpy as np
import pytest

from aeon.benchmarking.metrics.anomaly_detection._util import check_y


@pytest.mark.parametrize(
    ("inf_is_1", "neginf_is_0", "nan_is_0", "expected"),
    [
        (True, True, True, np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5])),
        (False, True, True, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])),
        (True, False, True, np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5])),
        (False, False, True, np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5])),
        (False, True, False, np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5])),
        (True, True, False, np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5])),
    ],
)
def test_check_y_nonfinite_handling(inf_is_1, neginf_is_0, nan_is_0, expected):
    """Test +inf, -inf, and NaN flags are handled independently."""
    y_true = np.array([0, 1, 0, 1, 0, 1, 0])
    y_score = np.array([np.inf, np.inf, -np.inf, -np.inf, np.nan, np.nan, 0.5])

    _, cleaned = check_y(
        y_true,
        y_score,
        force_y_pred_continuous=True,
        inf_is_1=inf_is_1,
        neginf_is_0=neginf_is_0,
        nan_is_0=nan_is_0,
    )
    np.testing.assert_array_equal(cleaned, expected)
