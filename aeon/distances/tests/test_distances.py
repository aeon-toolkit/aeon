"""Tests for computing distances."""

import numpy as np
import pytest
from numpy.testing import assert_almost_equal

from aeon.distances import (
    alignment_path,
    cost_matrix,
    get_distance_function_names,
    pairwise_distance,
)
from aeon.distances import distance as compute_distance
from aeon.distances._distance import (
    DISTANCES,
    MIN_DISTANCES,
    SINGLE_POINT_NOT_SUPPORTED_DISTANCES,
    UNEQUAL_LENGTH_SUPPORT_DISTANCES,
    DistanceType,
    _custom_func_pairwise,
    _resolve_key_from_distance,
)
from aeon.testing.data_generation import (
    make_example_1d_numpy,
    make_example_2d_numpy_series,
)
from aeon.testing.expected_results.expected_distance_results import (
    _expected_distance_results,
)

UNEQUAL_LENGTH_NOT_SUPPORTED_DISTANCES = ["shift_scale"]


def _validate_distance_result(
    x, y, name, distance, symmetric, expected_result=10, check_xy_permuted=True
):
    """
    Validate the distance result by comparing it with the expected result.

    Parameters
    ----------
    x (np.ndarray): First array.
    y (np.ndarray): Second array.
    name (str): Name of the distance method.
    distance (callable): Distance function.
    expected_result (float): Expected distance result.
    check_xy_permuted: (bool): recursively call with swapped series
    """
    original_x = x.copy()
    original_y = y.copy()
    if expected_result is None:
        return

    dist_result = distance(x, y)
    assert isinstance(dist_result, float)
    assert_almost_equal(dist_result, expected_result)
    assert_almost_equal(dist_result, compute_distance(x, y, method=name))
    assert_almost_equal(dist_result, compute_distance(x, y, method=distance))

    dist_result_to_self = distance(x, x)
    assert isinstance(dist_result_to_self, float)

    # If unequal length swap where x and y are to ensure it works both ways around

    if symmetric and original_x.shape[-1] != original_y.shape[-1] and check_xy_permuted:
        _validate_distance_result(
            original_y,
            original_x,
            name,
            distance,
            symmetric,
            expected_result,
            check_xy_permuted=False,
        )


@pytest.mark.parametrize("dist", DISTANCES)
def test_distances(dist):
    """Test distance functions."""
    # For now skipping mindist
    if dist["name"] in MIN_DISTANCES:
        return

    # ================== Test equal length ==================
    # Test univariate of shape (n_timepoints,)
    _validate_distance_result(
        make_example_1d_numpy(10, random_state=1),
        make_example_1d_numpy(10, random_state=2),
        dist["name"],
        dist["distance"],
        dist["symmetric"],
        _expected_distance_results[dist["name"]][0],
    )

    # Test univariate of shape (1, n_timepoints)
    _validate_distance_result(
        make_example_2d_numpy_series(10, 1, random_state=1),
        make_example_2d_numpy_series(10, 1, random_state=2),
        dist["name"],
        dist["distance"],
        dist["symmetric"],
        _expected_distance_results[dist["name"]][0],
    )

    # Test multivariate of shape (n_channels, n_timepoints)
    _validate_distance_result(
        make_example_2d_numpy_series(10, 1, random_state=1),
        make_example_2d_numpy_series(10, 1, random_state=2),
        dist["name"],
        dist["distance"],
        dist["symmetric"],
        _expected_distance_results[dist["name"]][1],
    )

    # ================== Test unequal length ==================
    if dist["name"] in UNEQUAL_LENGTH_SUPPORT_DISTANCES:
        # Test univariate unequal length of shape (n_timepoints,)
        _validate_distance_result(
            make_example_1d_numpy(5, random_state=1),
            make_example_1d_numpy(10, random_state=2),
            dist["name"],
            dist["distance"],
            dist["symmetric"],
            _expected_distance_results[dist["name"]][2],
        )

        # Test univariate unequal length of shape (1, n_timepoints)
        _validate_distance_result(
            make_example_2d_numpy_series(5, 1, random_state=1),
            make_example_2d_numpy_series(10, 1, random_state=2),
            dist["name"],
            dist["distance"],
            dist["symmetric"],
            _expected_distance_results[dist["name"]][2],
        )

        # Test multivariate unequal length of shape (n_channels, n_timepoints)
        _validate_distance_result(
            make_example_2d_numpy_series(5, 5, random_state=1),
            make_example_2d_numpy_series(10, 10, random_state=2),
            dist["name"],
            dist["distance"],
            dist["symmetric"],
            _expected_distance_results[dist["name"]][3],
        )

    # ============== Test single point series ==============
    if dist["name"] not in SINGLE_POINT_NOT_SUPPORTED_DISTANCES:
        # Test single point univariate of shape (1,)
        _validate_distance_result(
            np.array([10.0]),
            np.array([15.0]),
            dist["name"],
            dist["distance"],
            dist["symmetric"],
            _expected_distance_results[dist["name"]][4],
        )

        # Test single point univariate of shape (1, 1)
        _validate_distance_result(
            np.array([[10.0]]),
            np.array([[15.0]]),
            dist["name"],
            dist["distance"],
            dist["symmetric"],
            _expected_distance_results[dist["name"]][4],
        )


def test_get_distance_function_names():
    """Test get_distance_function_names."""
    assert get_distance_function_names() == sorted([dist["name"] for dist in DISTANCES])


def test_resolve_key_from_distance():
    """Test _resolve_key_from_distance."""
    with pytest.raises(ValueError, match="Unknown method"):
        _resolve_key_from_distance(method="FOO", key="cost_matrix")
    with pytest.raises(ValueError):
        _resolve_key_from_distance(method="dtw", key="FOO")

    def foo(x, y):
        return 0

    assert callable(_resolve_key_from_distance(foo, key="FOO"))


def test_incorrect_inputs():
    """Test the handling of incorrect inputs."""
    x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    y = np.array([[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]])
    with pytest.raises(
        ValueError,
        match="Method must be one of the supported strings or a callable",
    ):
        compute_distance(x, y, method="FOO")
    with pytest.raises(
        ValueError,
        match="Method must be one of the supported strings or a callable",
    ):
        pairwise_distance(x, y, method="FOO")
    with pytest.raises(ValueError, match="Method must be one of the supported strings"):
        alignment_path(x, y, method="FOO")
    with pytest.raises(ValueError, match="Method must be one of the supported strings"):
        cost_matrix(x, y, method="FOO")

    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    with pytest.raises(ValueError, match="dist_func must be a callable"):
        _custom_func_pairwise(x, dist_func=None)


@pytest.mark.parametrize(
    "dtype_x,dtype_y",
    [
        (np.float64, np.int64),
        (np.int64, np.float64),
        (np.float32, np.float64),
        (np.float64, np.float32),
        (np.int32, np.float64),
    ],
)
@pytest.mark.parametrize("len_x,len_y", [(4, 4), (4, 3), (3, 4)])
def test_dtw_distance_mixed_dtypes(dtype_x, dtype_y, len_x, len_y):
    """Test that dtw_distance supports series with different dtypes (Issue #3826)."""
    from aeon.distances import dtw_cost_matrix, dtw_distance

    x = np.arange(1, len_x + 1, dtype=dtype_x)
    y = np.arange(2, len_y + 2, dtype=dtype_y)
    dist = dtw_distance(x, y)
    expected = dtw_cost_matrix(x, y)[-1, -1]
    assert dist == pytest.approx(expected, rel=1e-12)


def test_dtw_pairwise_distance_mixed_dtypes():
    """Test pairwise DTW distance with mixed dtypes."""
    from aeon.distances import dtw_pairwise_distance

    X = np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float64)
    Y = np.array([[[1, 2, 3]]], dtype=np.int64)
    res = dtw_pairwise_distance(X, Y)
    assert res.shape == (1, 1)
    assert res[0, 0] == pytest.approx(1.0, rel=1e-12)


def test_kneighbors_classifier_dtw_mixed_dtypes():
    """Test KNeighborsTimeSeriesClassifier with DTW on mixed-dtype inputs."""
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(4, 1, 6)).astype(np.float64)
    y_train = np.array([0, 1, 0, 1])

    clf = KNeighborsTimeSeriesClassifier(distance="dtw")
    clf.fit(X_train, y_train)

    X_test_int = np.arange(12, dtype=np.int64).reshape(2, 1, 6)
    preds = clf.predict(X_test_int)
    assert preds.shape == (2,)

    X_test_f32 = rng.normal(size=(2, 1, 6)).astype(np.float32)
    preds_f32 = clf.predict(X_test_f32)
    assert preds_f32.shape == (2,)


@pytest.mark.parametrize(
    "dtype_x,dtype_y",
    [(np.float32, np.float32), (np.float32, np.float64), (np.float64, np.float32)],
)
def test_dtw_gi_float32(dtype_x, dtype_y):
    """Test that dtw_gi accepts float32 input and matches the float64 result."""
    from aeon.distances import (
        dtw_gi_alignment_path,
        dtw_gi_cost_matrix,
        dtw_gi_distance,
        dtw_gi_pairwise_distance,
    )

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 2, 8))
    x, y = X[0], X[1]
    x_, y_ = x.astype(dtype_x), y.astype(dtype_y)

    assert dtw_gi_distance(x_, y_) == pytest.approx(dtw_gi_distance(x, y), rel=1e-5)
    assert dtw_gi_distance(x_[0], y_[0]) == pytest.approx(
        dtw_gi_distance(x[0], y[0]), rel=1e-5
    )
    np.testing.assert_allclose(
        dtw_gi_cost_matrix(x_, y_), dtw_gi_cost_matrix(x, y), rtol=1e-5
    )
    path, dist = dtw_gi_alignment_path(x_, y_)
    path64, dist64 = dtw_gi_alignment_path(x, y)
    assert path == path64
    assert dist == pytest.approx(dist64, rel=1e-5)
    np.testing.assert_allclose(
        dtw_gi_pairwise_distance(X.astype(dtype_x), X.astype(dtype_y)),
        dtw_gi_pairwise_distance(X),
        rtol=1e-5,
        atol=1e-8,
    )

    init_p = np.eye(2, dtype=np.float32)
    assert dtw_gi_distance(x_, y_, init_p=init_p) == pytest.approx(
        dtw_gi_distance(x, y), rel=1e-5
    )


@pytest.mark.parametrize(
    "dist",
    [d for d in DISTANCES if d["type"] == DistanceType.ELASTIC],
    ids=lambda d: d["name"],
)
def test_elastic_distances_non_contiguous_1d(dist):
    """Test elastic distances accept non-contiguous 1D arrays, such as x[::-1]."""
    x = make_example_1d_numpy(n_timepoints=12, random_state=1)
    y = make_example_1d_numpy(n_timepoints=12, random_state=2)
    x_view, y_view = x[::-1], y[::2]
    x_copy, y_copy = x_view.copy(), y_view.copy()
    assert not x_view.flags.c_contiguous and not y_view.flags.c_contiguous

    assert_almost_equal(
        dist["distance"](x_view, y_view), dist["distance"](x_copy, y_copy)
    )
    if dist.get("cost_matrix") is not None:
        np.testing.assert_allclose(
            dist["cost_matrix"](x_view, y_view), dist["cost_matrix"](x_copy, y_copy)
        )
    if dist.get("alignment_path") is not None:
        path, distance = dist["alignment_path"](x_view, y_view)
        path_copy, distance_copy = dist["alignment_path"](x_copy, y_copy)
        assert path == path_copy
        assert_almost_equal(distance, distance_copy)
