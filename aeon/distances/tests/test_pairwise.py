"""Test for pairwise distances."""

import re

import numpy as np
import pytest
from numba import config, njit
from numpy.testing import assert_almost_equal

import aeon.distances as aeon_distances
from aeon.distances import dtw_distance, dtw_pairwise_distance
from aeon.distances import pairwise_distance as compute_pairwise_distance
from aeon.distances._distance import (
    DISTANCES,
    MIN_DISTANCES,
    SINGLE_POINT_NOT_SUPPORTED_DISTANCES,
    SYMMETRIC_DISTANCES,
)
from aeon.distances.elastic._msm import _cost_dependent
from aeon.distances.pointwise._euclidean import _univariate_euclidean_distance
from aeon.distances.pointwise._squared import _univariate_squared_distance
from aeon.testing.data_generation import (
    make_example_1d_numpy,
    make_example_2d_numpy_collection,
    make_example_2d_numpy_list,
    make_example_2d_numpy_series,
    make_example_3d_numpy,
    make_example_3d_numpy_list,
)


def _make_3d_series(x: np.ndarray) -> np.ndarray:
    n_channels = x.ndim
    if n_channels == 1:
        shape = x.shape
        _x = np.reshape(x, (1, 1, shape[0]))
    elif n_channels == 2:
        shape = x.shape
        _x = np.reshape(x, (shape[0], 1, shape[1]))
    elif n_channels > 3:
        raise ValueError(
            "The matrix provided has more than 3 dimensions. This is not "
            "supported. Please provide a matrix with less than "
            "3 dimensions"
        )
    else:
        _x = x
    return _x


def _validate_pairwise_result(
    x: np.ndarray,
    name,
    distance,
    pairwise_distance,
):
    """Validate pairwise result.

    Parameters
    ----------
    x: Input np.ndarray.
    name: Name of the distance method.
    distance: Distance function.
    pairwise_distance: Pairwise distance function.
    """
    symmetric = name in SYMMETRIC_DISTANCES
    pairwise_result = pairwise_distance(x)

    expected_size = (len(x), len(x))

    assert isinstance(pairwise_result, np.ndarray)
    assert pairwise_result.shape == expected_size
    assert_almost_equal(
        pairwise_result, compute_pairwise_distance(x, method=name, symmetric=symmetric)
    )
    assert_almost_equal(
        pairwise_result,
        compute_pairwise_distance(x, method=distance, symmetric=symmetric),
    )

    if isinstance(x, np.ndarray):
        x = _make_3d_series(x)

    matrix = np.zeros((len(x), len(x)))

    for i in range(len(x)):
        curr_x = x[i]
        for j in range(len(x)):
            curr_y = x[j]
            matrix[i, j] = distance(curr_x, curr_y)

    assert np.allclose(matrix, pairwise_result)


def _validate_multiple_to_multiple_result(
    x,
    y,
    name,
    distance,
    multiple_to_multiple_distance,
    check_xy_permuted=True,
):
    """
    Validate multiple to multiple result.

    Parameters
    ----------
    x: Input array.
    y: Input array.
    name: Name of the distance method.
    distance: Distance function.
    multiple_to_multiple_distance: Mul-to-Mul distance function.
    check_xy_permuted: recursively call with swapped series
    """
    original_x = x.copy()
    original_y = y.copy()
    multiple_to_multiple_result = multiple_to_multiple_distance(x, y)

    if (
        isinstance(x, np.ndarray)
        and x.ndim == 1
        and isinstance(y, np.ndarray)
        and y.ndim == 1
    ):
        expected_size = (1, 1)
    else:
        expected_size = (len(x), len(y))

    assert isinstance(multiple_to_multiple_result, np.ndarray)
    assert multiple_to_multiple_result.shape == expected_size

    assert_almost_equal(
        multiple_to_multiple_result, compute_pairwise_distance(x, y, method=name)
    )
    assert_almost_equal(
        multiple_to_multiple_result,
        compute_pairwise_distance(x, y, method=distance),
    )

    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        x = _make_3d_series(x)
        y = _make_3d_series(y)

    matrix = np.zeros((len(x), len(y)))

    for i in range(len(x)):
        curr_x = x[i]
        for j in range(len(y)):
            curr_y = y[j]
            matrix[i, j] = distance(curr_x, curr_y)

    assert np.allclose(matrix, multiple_to_multiple_result)

    # If unequal length swap where x and y are to ensure it works both ways around
    if check_xy_permuted and (
        isinstance(x, list) or isinstance(y, list) or x.shape[-1] != y.shape[-1]
    ):
        _validate_multiple_to_multiple_result(
            original_y,
            original_x,
            name,
            distance,
            multiple_to_multiple_distance,
            check_xy_permuted=False,
        )


def _validate_single_to_multiple_result(
    x, y, name, distance, single_to_multiple_distance
):
    """
    Validate single to multiple result.

    Parameters
    ----------
    x: Input array.
    y: Input array.
    name: Name of the distance method.
    distance: Distance function.
    single_to_multiple_distance: Single to multiple distance function.
    run_inverse: Boolean that reruns the test with x and y swapped in position
    """
    symmetric = name in SYMMETRIC_DISTANCES
    single_to_multiple_result = single_to_multiple_distance(x, y)

    expected_size = len(y)
    if isinstance(y, np.ndarray) and y.ndim == 1:
        expected_size = 1

    assert isinstance(single_to_multiple_result, np.ndarray)

    if isinstance(x, np.ndarray):
        x_shape = x.shape
    else:
        x_shape = (len(x), *x[0].shape)

    if isinstance(y, np.ndarray):
        y_shape = y.shape
    else:
        y_shape = (len(y), *y[0].shape)

    if len(x_shape) > len(y_shape):
        assert single_to_multiple_result.shape[0] == expected_size
    else:
        assert single_to_multiple_result.shape[1] == expected_size
    assert_almost_equal(
        single_to_multiple_result,
        compute_pairwise_distance(x, y, method=name, symmetric=symmetric),
    )
    assert_almost_equal(
        single_to_multiple_result,
        compute_pairwise_distance(x, y, method=distance, symmetric=symmetric),
    )

    if len(x_shape) < len(y_shape):
        x, y = y, x

    if not isinstance(x, np.ndarray):
        y = np.array(y)

    for i in range(single_to_multiple_result.shape[-1]):
        curr = single_to_multiple_result[0, i]
        curr_x = x[i]
        if y.ndim == 1:
            y = y.reshape(1, -1)
        if curr_x.ndim == 1:
            curr_x = curr_x.reshape(1, -1)

        if symmetric:
            dist = distance(curr_x, y)
        else:
            dist = distance(y, curr_x)
        assert_almost_equal(dist, curr)


def _supports_nonequal_length(dist) -> bool:
    anns = dist["pairwise_distance"].__annotations__
    return any(
        param in anns and str(list) in str(anns[param])
        for param in ["x", "X", "y", "Y"]
    )


@pytest.mark.parametrize("dist", DISTANCES)
def test_pairwise_distance(dist):
    """Test pairwise distance function."""
    # Skip for now
    if dist["name"] in MIN_DISTANCES:
        return
    # ================== Test equal length ==================
    # Test collection of univariate time series in the shape (n_cases, n_timepoints)
    _validate_pairwise_result(
        make_example_2d_numpy_collection(5, 5, random_state=1, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test collection of univariate time series in the shape
    # (n_cases, n_channels, n_timepoints)
    _validate_pairwise_result(
        make_example_3d_numpy(5, 1, 5, random_state=1, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test collection of multivariate time series in the shape
    # (n_cases, n_channels, n_timepoints)
    _validate_pairwise_result(
        make_example_3d_numpy(5, 5, 5, random_state=1, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # ================== Test unequal length ==================
    if _supports_nonequal_length(dist):
        # Test collection of unequal length univariate time series in the shape
        # (n_cases, n_timepoints)
        _validate_pairwise_result(
            make_example_2d_numpy_list(5, random_state=1, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test collection of unequal length univariate time series in the shape
        # (n_cases, n_channels, n_timepoints)
        _validate_pairwise_result(
            make_example_3d_numpy_list(5, 1, random_state=1, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test collection of unequal length multivariate time series in the shape
        # (n_cases, n_channels, n_timepoints)
        _validate_pairwise_result(
            make_example_3d_numpy_list(5, 5, random_state=1, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

    # ============== Test single point series ==============
    if dist["name"] not in SINGLE_POINT_NOT_SUPPORTED_DISTANCES:
        # Test single point univariate of shape (1, 1)
        _validate_pairwise_result(
            np.array([[10.0]]),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )


@pytest.mark.parametrize("dist", DISTANCES)
def test_multiple_to_multiple_distances(dist):
    """Test multiple to multiple distances."""
    # Skip for now
    if dist["name"] in MIN_DISTANCES:
        return
    # ================== Test equal length ==================
    # Test passing two singular univariate time series of shape (n_timepoints,)
    if dist["name"] != "scale_shift":
        _validate_multiple_to_multiple_result(
            make_example_1d_numpy(5, random_state=1),
            make_example_1d_numpy(5, random_state=2),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

    # Test passing two collections of univariate time series of shape
    # (n_cases, n_timepoints)
    _validate_multiple_to_multiple_result(
        make_example_2d_numpy_collection(5, 5, random_state=1, return_y=False),
        make_example_2d_numpy_collection(10, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test passing two collections of univariate time series of shape
    # (n_cases, 1, n_timepoints)
    _validate_multiple_to_multiple_result(
        make_example_3d_numpy(5, 1, 5, random_state=1, return_y=False),
        make_example_3d_numpy(10, 1, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test passing two collections of multivariate time series of shape
    # (n_cases, n_channels, n_timepoints)
    _validate_multiple_to_multiple_result(
        make_example_3d_numpy(5, 5, 5, random_state=1, return_y=False),
        make_example_3d_numpy(10, 5, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # ==================== Unequal length tests ====================
    if _supports_nonequal_length(dist):
        # Test passing two singular unequal length univariate time series of shape
        # (n_timepoints,) and (m_timepoints,)
        _validate_multiple_to_multiple_result(
            make_example_1d_numpy(5, random_state=1),
            make_example_1d_numpy(3, random_state=2),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test passing two collections of unequal length univariate time series of shape
        # (n_cases, n_timepoints) and (n_cases, m_timepoints)
        _validate_multiple_to_multiple_result(
            make_example_2d_numpy_list(5, random_state=1, return_y=False),
            make_example_2d_numpy_list(10, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test passing two collections of unequal length univariate time series of shape
        # (n_cases, 1, n_timepoints) and (n_cases, 1, m_timepoints)
        _validate_multiple_to_multiple_result(
            make_example_3d_numpy_list(5, 1, random_state=1, return_y=False),
            make_example_3d_numpy_list(10, 1, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test passing two collections of unequal length  multivariate time series of
        # shape (n_cases, n_channels, m_timepoints) and (n_cases, n_channels,
        # n_timepoints)
        _validate_multiple_to_multiple_result(
            make_example_3d_numpy_list(5, 5, random_state=1, return_y=False),
            make_example_3d_numpy_list(10, 5, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

    # ============== Test single point series ==============
    if dist["name"] not in SINGLE_POINT_NOT_SUPPORTED_DISTANCES:
        # Test single point univariate of shape (1,)
        _validate_multiple_to_multiple_result(
            np.array([10.0]),
            np.array([15.0]),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test single point univariate of shape (1, 1)
        _validate_multiple_to_multiple_result(
            np.array([[10.0]]),
            np.array([[15.0]]),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )


@pytest.mark.parametrize("dist", DISTANCES)
def test_single_to_multiple_distances(dist):
    """Test single to multiple distances."""
    # Skip for now
    if dist["name"] in MIN_DISTANCES:
        return
    # ================== Test equal length ==================
    # Test passing a singular univariate time series of shape (n_timepoints,) compared
    # to a collection of univariate time series of shape (n_cases, n_timepoints)
    _validate_single_to_multiple_result(
        make_example_1d_numpy(5, random_state=1),
        make_example_2d_numpy_collection(5, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test passing a singular univariate time series of shape (n_timepoints,) compared
    # to a collection of univariate time series of shape (n_cases, 1, n_timepoints)
    _validate_single_to_multiple_result(
        make_example_1d_numpy(5, random_state=1),
        make_example_3d_numpy(5, 1, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test passing a singular univariate time series of shape (1, n_timepoints) compared
    # to a collection of univariate time series of shape (n_cases, 1, n_timepoints)
    _validate_single_to_multiple_result(
        make_example_2d_numpy_series(5, 1, random_state=1),
        make_example_3d_numpy(5, 1, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # Test passing a singular multivariate time series of shape
    # (n_channels, n_timepoints) compared to a collection of multivariate time series
    # of shape (n_cases, n_channels, n_timepoints)
    _validate_single_to_multiple_result(
        make_example_2d_numpy_series(5, 5, random_state=1),
        make_example_3d_numpy(5, 5, 5, random_state=2, return_y=False),
        dist["name"],
        dist["distance"],
        dist["pairwise_distance"],
    )

    # ==================== Unequal length tests ====================
    if _supports_nonequal_length(dist):
        # Test passing a singular univariate time series of shape (n_timepoints,)
        # compared to a collection of unequal length univariate time series of shape
        # (n_cases, m_timepoints)
        _validate_single_to_multiple_result(
            make_example_1d_numpy(5, random_state=1),
            make_example_2d_numpy_list(5, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test passing a singular univariate time series of shape (1, n_timepoints)
        # compare to a collection of unequal length univariate time series of shape
        # (n_cases, m_timepoints)
        _validate_single_to_multiple_result(
            make_example_2d_numpy_series(5, 1, random_state=1),
            make_example_2d_numpy_list(5, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test passing a singular univariate time series of shape (n_timepoints,)
        # compared to a collection of unequal length univariate time series of shape
        # (n_cases, 1, m_timepoints)
        _validate_single_to_multiple_result(
            make_example_1d_numpy(5, random_state=1),
            make_example_3d_numpy_list(5, 1, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test passing a singular univariate time series of shape (1, n_timepoints)
        # compared to a collection of unequal length univariate time series of shape
        # (n_cases, 1, m_timepoints)
        _validate_single_to_multiple_result(
            make_example_2d_numpy_series(5, 1, random_state=1),
            make_example_3d_numpy_list(5, 1, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

    # ============== Test single point series ==============
    if dist["name"] not in SINGLE_POINT_NOT_SUPPORTED_DISTANCES:
        # Test single point univariate of shape (1,) compared to a collection of a
        # single univariate time series in the shape (n_cases, 1)
        _validate_single_to_multiple_result(
            np.array([10.0]),
            make_example_2d_numpy_collection(5, 1, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test single point univariate of shape (1, 1) compared to a collection of a
        # single univariate time series in the shape (n_cases, 1, 1)
        _validate_single_to_multiple_result(
            np.array([[10.0]]),
            make_example_3d_numpy(5, 1, 1, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )

        # Test a multivariate single point series in the shape (n_channels, 1)
        # compared to a collection of a single multivariate time series in the shape
        # (n_cases, n_channels, 1)
        _validate_single_to_multiple_result(
            make_example_2d_numpy_collection(5, 1, random_state=1, return_y=False),
            make_example_3d_numpy(5, 5, 1, random_state=2, return_y=False),
            dist["name"],
            dist["distance"],
            dist["pairwise_distance"],
        )


@pytest.mark.parametrize("seed", [1, 10, 42, 52, 100])
@pytest.mark.parametrize("dist", DISTANCES)
def test_pairwise_distance_non_negative(dist, seed):
    """Most estimators require distances to be non-negative."""
    # Skip for now
    if dist["name"] in MIN_DISTANCES:
        return
    X = make_example_3d_numpy(
        n_cases=5, n_channels=1, n_timepoints=10, random_state=seed, return_y=False
    )
    X2 = make_example_3d_numpy(
        n_cases=10, n_channels=1, n_timepoints=10, random_state=seed + 1, return_y=False
    )
    pairwise = dist["pairwise_distance"]
    Xt2 = pairwise(X2, X)
    assert Xt2.min() >= 0, f"Distance {dist['name']} is negative"


@pytest.mark.multithreading
@pytest.mark.parametrize("dist", DISTANCES)
@pytest.mark.parametrize("n_jobs", [2, -1])
def test_pairwise_distance_n_jobs_equals_serial(dist, n_jobs):
    """Ensure parallel n_jobs yields same result as serial (n_jobs=1)."""
    if dist["name"] in MIN_DISTANCES:
        return
    X1 = make_example_2d_numpy_collection(5, 5, random_state=1, return_y=False)
    X2 = make_example_3d_numpy(5, 3, 7, random_state=2, return_y=False)

    for X in (X1, X2):
        serial = dist["pairwise_distance"](X, n_jobs=1)
        parallel = dist["pairwise_distance"](X, n_jobs=n_jobs)
        assert isinstance(parallel, np.ndarray)
        assert serial.shape == parallel.shape
        assert_almost_equal(serial, parallel)


@pytest.mark.parametrize("use_y", [False, True])
@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"window": -0.1}, ValueError),
        ({"window": 1.1}, ValueError),
        ({"itakura_max_slope": -0.1}, ValueError),
        ({"itakura_max_slope": 1.1}, ValueError),
        # floor(slope * min_length) == 0
        ({"itakura_max_slope": 0.01}, ZeroDivisionError),
    ],
)
def test_dtw_pairwise_distance_invalid_parameters(kwargs, error, use_y):
    """Test dtw_pairwise_distance raises on invalid window parameters."""
    X = make_example_2d_numpy_collection(5, 10, random_state=1, return_y=False)
    y = make_example_2d_numpy_collection(4, 10, random_state=2, return_y=False)
    with pytest.raises(error):
        dtw_pairwise_distance(X, y if use_y else None, **kwargs)


@pytest.mark.parametrize("use_y", [False, True])
@pytest.mark.parametrize("length", [1, 2])
def test_dtw_pairwise_distance_itakura_short_first_series(length, use_y):
    """Test dtw_pairwise_distance raises when a series in X is too short."""
    long = [np.random.RandomState(i).random(10) for i in range(3)]
    short = [np.random.RandomState(i).random(length) for i in range(3)]
    with pytest.raises(ZeroDivisionError):
        if use_y:
            dtw_pairwise_distance(short, long, itakura_max_slope=1.0)
        else:
            dtw_pairwise_distance(long + short, itakura_max_slope=1.0)


def test_dtw_pairwise_distance_itakura_short_second_series():
    """Test dtw_pairwise_distance allows a short series in y, as dtw_distance does."""
    x = np.arange(10, dtype=float)
    y = np.arange(2, dtype=float)
    expected = dtw_distance(x, y, itakura_max_slope=1.0)
    assert_almost_equal(
        dtw_pairwise_distance([x], [y], itakura_max_slope=1.0), [[expected]]
    )


@pytest.mark.parametrize("kwargs", [{"window": 0.5}, {"itakura_max_slope": 0.5}])
def test_dtw_pairwise_distance_unequal_length(kwargs):
    """Test dtw_pairwise_distance with valid parameters matches dtw_distance."""
    X = [np.random.RandomState(i).random(8 + i) for i in range(4)]
    y = [np.random.RandomState(10 + i).random(9 + i) for i in range(3)]

    self_pairwise = dtw_pairwise_distance(X, **kwargs)
    assert self_pairwise.shape == (4, 4)
    for i in range(4):
        for j in range(4):
            assert_almost_equal(self_pairwise[i, j], dtw_distance(X[i], X[j], **kwargs))

    x_vs_y = dtw_pairwise_distance(X, y, **kwargs)
    assert x_vs_y.shape == (4, 3)
    for i in range(4):
        for j in range(3):
            assert_almost_equal(x_vs_y[i, j], dtw_distance(X[i], y[j], **kwargs))


@pytest.mark.parametrize("n_channels", [1, 2])
def test_minkowski_pairwise_weights_match_single_series(n_channels):
    """Weights must be series-shaped and applied uniformly to every pair (#3861).

    Previously the pairwise helpers indexed w by case, causing out-of-bounds
    reads, crashes on multivariate input, and asymmetric X-to-y vs y-to-X.
    """
    from aeon.distances import minkowski_distance, minkowski_pairwise_distance

    rng = np.random.default_rng(0)
    n_timepoints = 5

    X = rng.normal(size=(4, n_channels, n_timepoints))
    Y = rng.normal(size=(3, n_channels, n_timepoints))
    w = np.abs(rng.normal(size=(n_channels, n_timepoints)))

    expected_self = np.array(
        [[minkowski_distance(a, b, p=2, w=w) for b in X] for a in X]
    )
    expected_xy = np.array([[minkowski_distance(a, b, p=2, w=w) for b in Y] for a in X])

    got_self = minkowski_pairwise_distance(X, p=2, w=w)
    got_xy = minkowski_pairwise_distance(X, Y, p=2, w=w)

    assert_almost_equal(got_self, expected_self)
    assert_almost_equal(got_xy, expected_xy)
    # Symmetry under swap of arguments
    assert_almost_equal(minkowski_pairwise_distance(Y, X, p=2, w=w), expected_xy.T)


def test_minkowski_pairwise_invalid_inputs():
    """Invalid p, negative weights, shape mismatches raise ValueError (#3861)."""
    from aeon.distances import minkowski_pairwise_distance

    rng = np.random.default_rng(1)
    X = rng.normal(size=(3, 1, 5))
    Y = rng.normal(size=(2, 1, 5))
    w = np.abs(rng.normal(size=(1, 5)))

    with pytest.raises(ValueError, match="p should be greater or equal to 1"):
        minkowski_pairwise_distance(X, p=0.5)

    with pytest.raises(ValueError, match="p should be greater or equal to 1"):
        minkowski_pairwise_distance(X, Y, p=0.0)

    with pytest.raises(ValueError, match="non-negative"):
        minkowski_pairwise_distance(X, p=2, w=-w)

    with pytest.raises(ValueError, match="same shape as every series in X"):
        minkowski_pairwise_distance(X, p=2, w=np.ones(5))

    # Mismatch only in y (fewer channels)
    Y_bad = rng.normal(size=(2, 2, 5))
    with pytest.raises(ValueError, match="same shape as every series in y"):
        minkowski_pairwise_distance(X, Y_bad, p=2, w=w)

    # Unequal-length collection with matching series-shaped weights is ok when
    # every series has the same shape as w; a series whose shape differs must fail.
    X_uneq = [np.ones((1, 5)), np.ones((1, 6))]
    with pytest.raises(ValueError, match="same shape as every series in X"):
        minkowski_pairwise_distance(X_uneq, p=2, w=w)


@pytest.mark.parametrize("name", ["ddtw", "wddtw"])
@pytest.mark.parametrize("kwargs", [{"window": 0.1}, {"itakura_max_slope": 0.5}])
def test_derivative_dtw_pairwise_matches_single_with_bounding(name, kwargs):
    """Pairwise ddtw and wddtw must use the bounding matrix of the derivatives."""
    x = make_example_3d_numpy(3, 1, 30, return_y=False, random_state=0)
    single = getattr(aeon_distances, f"{name}_distance")
    pairwise = getattr(aeon_distances, f"{name}_pairwise_distance")

    expected = np.array([[single(a[0], b[0], **kwargs) for b in x] for a in x])
    assert_almost_equal(pairwise(x, **kwargs), expected)
    assert_almost_equal(pairwise(x, x, **kwargs), expected)


@pytest.mark.parametrize(
    "name",
    [
        "adtw",
        "ddtw",
        "edr",
        "erp",
        "lcss",
        "msm",
        "shape_dtw",
        "soft_dtw",
        "twe",
        "wddtw",
        "wdtw",
    ],
)
def test_windowed_pairwise_mixed_lengths_x_single_length_y(name):
    """Pairwise results must match single distances for mixed-length X.

    Regression test for gh-4150: the unequal-length flag computed for X was
    overwritten by the flag for y, so a single bounding matrix built from the
    first pair was reused for series of other lengths.
    """
    rng = np.random.default_rng(0)
    long_ = rng.normal(size=(1, 12))
    short = rng.normal(size=(1, 6))
    other = rng.normal(size=(1, 9))
    X = [long_, short]
    y = [other]

    single = getattr(aeon_distances, f"{name}_distance")
    pairwise = getattr(aeon_distances, f"{name}_pairwise_distance")
    expected = np.array([single(x, other, window=0.2) for x in X])
    got = pairwise(X, y, window=0.2)[:, 0]
    assert np.all(np.isfinite(got))
    assert_almost_equal(got, expected)


@pytest.mark.skipif(config.DISABLE_JIT, reason="Requires Numba JIT")
@pytest.mark.parametrize(
    "helper_name",
    ["squared", "euclidean", "msm_cost_dependent"],
)
def test_inner_distance_helpers_avoid_nrt_incref_on_slices(helper_name):
    """Inner-loop distance helpers must not emit NRT_incref on column slices.

    Regression test for gh-3705: when per-cell column views ``x[:, i]`` and
    ``y[:, j]`` are passed to a non-inlined ``@njit`` helper inside an elastic
    distance DP loop, Numba's ``refprune`` pass cannot eliminate the atomic
    ``NRT_incref``/``NRT_decref`` calls. Under ``prange`` with a single query
    series in ``y``, all threads contend on the same reference-count cache line.
    """
    if helper_name == "squared":

        @njit(cache=False, fastmath=True)
        def driver(x, y):
            total = 0.0
            for i in range(x.shape[1]):
                for j in range(y.shape[1]):
                    total += _univariate_squared_distance(x[:, i], y[:, j])
            return total

    elif helper_name == "euclidean":

        @njit(cache=False, fastmath=True)
        def driver(x, y):
            total = 0.0
            for i in range(x.shape[1]):
                for j in range(y.shape[1]):
                    total += _univariate_euclidean_distance(x[:, i], y[:, j])
            return total

    else:

        @njit(cache=False, fastmath=True)
        def driver(x, y):
            total = 0.0
            for i in range(1, x.shape[1]):
                for j in range(1, y.shape[1]):
                    total += _cost_dependent(x[:, i], x[:, i - 1], y[:, j], 1.0)
            return total

    rng = np.random.default_rng(0)
    x = rng.random((3, 8))
    y = rng.random((3, 8))
    driver(x, y)

    ir = "\n".join(driver.inspect_llvm().values())
    assert ir, "Expected compiled LLVM IR from Numba driver."
    increfs = re.findall(r"\bcall\b.*@NRT_incref\(", ir)
    assert len(increfs) == 0, (
        f"Unexpected NRT_incref calls for {helper_name}: {len(increfs)}"
    )
