"""ScaledLogit transform unit tests."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from aeon.transformations.series._scaled_logit import ScaledLogitSeriesTransformer

TEST_SERIES = np.array([30, 40, 60])


def test_scaled_logit_zero_upper_bound():
    """Test a zero upper bound uses both bounds, not the upper bound alone."""
    series = np.array([-8, -5, -2])
    expected = np.log((series + 10) / (0 - series))

    transformer = ScaledLogitSeriesTransformer(lower_bound=-10, upper_bound=0)
    assert_array_equal(transformer.fit_transform(series).squeeze(), expected)


@pytest.mark.parametrize(
    "lower, upper, output",
    [
        (10, 70, np.log((TEST_SERIES - 10) / (70 - TEST_SERIES))),
        (0, 70, np.log((TEST_SERIES - 0) / (70 - TEST_SERIES))),
        (None, 70, -np.log(70 - TEST_SERIES)),
        (10, None, np.log(TEST_SERIES - 10)),
        (None, None, TEST_SERIES),
    ],
)
def test_scaled_logit_transform(lower, upper, output):
    """Test forward and inverse values for each bound configuration."""
    transformer = ScaledLogitSeriesTransformer(lower, upper)
    y_transformed = transformer.fit_transform(TEST_SERIES)
    assert_array_equal(y_transformed.squeeze(), output)
    y_inverted = transformer.inverse_transform(y_transformed)
    np.testing.assert_allclose(
        y_inverted.squeeze(), TEST_SERIES, rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    "lower, upper, expected",
    [(0, 1, [0, 0.5, 1]), (-10, 0, [-10, -5, 0])],
)
def test_scaled_logit_inverse_extreme_values(lower, upper, expected):
    """Large logits should approach the bounds without overflowing."""
    transformer = ScaledLogitSeriesTransformer(lower, upper)
    transformer.fit(np.array([(lower + upper) / 2]))
    result = transformer.inverse_transform(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(result.squeeze(), expected)


def test_scaled_logit_bound_warnings():
    """Tests all warnings."""
    with pytest.warns(RuntimeWarning, match="not have values lower than lower_bound"):
        ScaledLogitSeriesTransformer(lower_bound=300, upper_bound=0).fit_transform(
            TEST_SERIES
        )

    with pytest.warns(RuntimeWarning, match="not have values greater than upper_bound"):
        ScaledLogitSeriesTransformer(lower_bound=300, upper_bound=0).fit_transform(
            TEST_SERIES
        )
