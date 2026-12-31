"""Test the miscellaneous distance functions."""

import numpy as np
from numpy.ma.testutils import assert_almost_equal

from aeon.distances import (
    shift_scale_invariant_best_shift,
    shift_scale_invariant_distance,
    shift_scale_invariant_pairwise_distance,
)
from aeon.testing.data_generation import (
    make_example_2d_numpy_series,
    make_example_3d_numpy,
)


def test_shift_scale_invariant_distance():
    """Test the shift-scale invariant distance shift function."""
    univ_x = make_example_2d_numpy_series(n_channels=1, n_timepoints=10, random_state=1)
    univ_y = make_example_2d_numpy_series(n_channels=1, n_timepoints=10, random_state=2)

    multi_x = make_example_2d_numpy_series(
        n_channels=3, n_timepoints=10, random_state=1
    )
    multi_y = make_example_2d_numpy_series(
        n_channels=3, n_timepoints=10, random_state=2
    )

    univariate_dist = shift_scale_invariant_distance(univ_x, univ_y)
    multivariate_dist = shift_scale_invariant_distance(multi_x, multi_y)

    univariate_shift = shift_scale_invariant_best_shift(univ_x, univ_y)
    multivariate_shift = shift_scale_invariant_best_shift(multi_x, multi_y)

    assert_almost_equal(univariate_dist, univariate_shift[0])
    assert_almost_equal(multivariate_dist, multivariate_shift[0])

    assert isinstance(univariate_shift[1], np.ndarray)
    assert univariate_shift[1].shape == (10,)
    assert isinstance(multivariate_shift[1], np.ndarray)
    assert multivariate_shift[1].shape == (3, 10)


def test_shift_scale_invariant_distance_float32():
    """Test that float32 input does not raise a numba TypingError (#3722).

    The zero-padding in the shift branches used to default to float64, which could
    not unify with the float32 input inside the numba-compiled distance.
    """
    x = make_example_2d_numpy_series(n_channels=1, n_timepoints=10, random_state=1)
    y = make_example_2d_numpy_series(n_channels=1, n_timepoints=10, random_state=2)

    dist64 = shift_scale_invariant_distance(x.astype(np.float64), y.astype(np.float64))
    dist32 = shift_scale_invariant_distance(x.astype(np.float32), y.astype(np.float32))

    assert_almost_equal(dist32, dist64, decimal=4)

    # A float32 input must also yield a float32 shifted output: the zero-padding
    # now matches the input dtype instead of forcing float64 (#3722).
    _, shifted32 = shift_scale_invariant_best_shift(
        x.astype(np.float32), y.astype(np.float32)
    )
    assert shifted32.dtype == np.float32


def test_shift_scale_pairwise_list_input():
    """List input gives the same result as array input with default max_shift."""
    X = make_example_3d_numpy(3, 2, 8, random_state=0, return_y=False)
    y = make_example_3d_numpy(2, 2, 8, random_state=1, return_y=False)
    pw = shift_scale_invariant_pairwise_distance
    np.testing.assert_allclose(pw(list(X)), pw(X))
    np.testing.assert_allclose(pw(list(X), list(y)), pw(X, y))
    np.testing.assert_allclose(pw(X, list(y)), pw(X, y))

    # univariate: lists of 1D arrays match 2D arrays
    X1, y1 = X[:, 0], y[:, 0]
    np.testing.assert_allclose(pw(list(X1)), pw(X1))
    np.testing.assert_allclose(pw(list(X1), list(y1)), pw(X1, y1))
