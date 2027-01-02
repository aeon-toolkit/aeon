"""Tests for DTW lower-bound functions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from aeon.distances import dtw_distance, dtw_envelope, lb_keogh
from aeon.distances.elastic._bounding_matrix import create_band_bounds
from aeon.distances.elastic._lower_bounds import (
    _compute_envelope_2d,
    _lb_keogh_from_envelope_2d,
)


def _brute_force_envelope(y, x_size, window=None, itakura_max_slope=None):
    """Compute exact envelope directly from create_band_bounds for testing."""
    is_1d = y.ndim == 1
    y_2d = y.reshape(1, -1) if is_1d else y
    j_start, j_end = create_band_bounds(
        x_size, y_2d.shape[1], window, itakura_max_slope
    )
    upper = np.empty((y_2d.shape[0], x_size), dtype=np.float64)
    lower = np.empty((y_2d.shape[0], x_size), dtype=np.float64)
    for c in range(y_2d.shape[0]):
        for i in range(x_size):
            if j_start[i] >= j_end[i]:
                upper[c, i] = np.inf
                lower[c, i] = -np.inf
            else:
                window_slice = y_2d[c, j_start[i] : j_end[i]]
                upper[c, i] = np.max(window_slice)
                lower[c, i] = np.min(window_slice)
    if is_1d:
        return upper[0], lower[0]
    return upper, lower


def test_lb_keogh_worked_example():
    """Test hand-computed values and asymmetry on a small series pair."""
    x = np.array([1.0, 5.0, 2.0, 3.0, 2.0])
    y = np.array([2.0, 2.0, 6.0, 1.0, 3.0])

    upper, lower = dtw_envelope(y, window=0.2)
    assert_array_equal(upper, [2.0, 6.0, 6.0, 6.0, 3.0])
    assert_array_equal(lower, [2.0, 2.0, 1.0, 1.0, 1.0])

    lb_xy = lb_keogh(x, y, window=0.2)
    lb_yx = lb_keogh(y, x, window=0.2)
    dtw = dtw_distance(x, y, window=0.2)

    assert lb_xy == pytest.approx(1.0)
    assert lb_yx == pytest.approx(2.0)
    assert dtw == pytest.approx(5.0)
    assert lb_xy <= dtw
    assert lb_yx <= dtw


@pytest.mark.parametrize("window", [None, 0.0, 0.05, 0.1, 0.25, 0.5, 1.0])
@pytest.mark.parametrize(
    "shape_pair",
    [((20,), (20,)), ((20,), (14,)), ((3, 18), (3, 18)), ((2, 16), (2, 22))],
)
def test_envelope_matches_brute_force_sakoe_chiba(window, shape_pair):
    """Test monotonic-deque envelope matches brute force for Sakoe-Chiba bands."""
    rng = np.random.default_rng(0)
    x_shape, y_shape = shape_pair
    y = rng.normal(size=y_shape)
    query_length = x_shape[-1]

    upper, lower = dtw_envelope(y, window=window, query_length=query_length)
    exp_upper, exp_lower = _brute_force_envelope(y, query_length, window=window)

    assert_allclose(upper, exp_upper)
    assert_allclose(lower, exp_lower)


@pytest.mark.parametrize("itakura_max_slope", [0.2, 0.5, 0.8, 1.0])
@pytest.mark.parametrize(
    "shape_pair", [((20,), (20,)), ((3, 16), (3, 16)), ((2, 12), (2, 18))]
)
def test_envelope_matches_brute_force_itakura(itakura_max_slope, shape_pair):
    """Test monotonic-deque envelope matches brute force for Itakura bounds."""
    rng = np.random.default_rng(1)
    x_shape, y_shape = shape_pair
    y = rng.normal(size=y_shape)
    query_length = x_shape[-1]

    upper, lower = dtw_envelope(
        y, itakura_max_slope=itakura_max_slope, query_length=query_length
    )
    exp_upper, exp_lower = _brute_force_envelope(
        y, query_length, itakura_max_slope=itakura_max_slope
    )

    assert_allclose(upper, exp_upper)
    assert_allclose(lower, exp_lower)


@pytest.mark.parametrize("window", [None, 0.0, 0.05, 0.1, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("n_channels", [0, 1, 3])
@pytest.mark.parametrize("length_pair", [(24, 24), (24, 17), (17, 24)])
def test_lb_keogh_admissibility_sakoe_chiba(window, n_channels, length_pair):
    """Test 0 <= lb_keogh <= dtw_distance for Sakoe-Chiba windows."""
    rng = np.random.default_rng(42)
    n_x, n_y = length_pair

    for _ in range(5):
        if n_channels == 0:
            x = rng.normal(size=n_x)
            y = rng.normal(size=n_y)
        else:
            x = rng.normal(size=(n_channels, n_x))
            y = rng.normal(size=(n_channels, n_y))

        lb = lb_keogh(x, y, window=window)
        dtw = dtw_distance(x, y, window=window)

        assert lb >= 0.0
        assert lb <= dtw + 1e-12


@pytest.mark.parametrize("itakura_max_slope", [0.2, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("n_channels", [0, 2])
@pytest.mark.parametrize("length_pair", [(25, 25), (25, 18), (18, 25)])
def test_lb_keogh_admissibility_itakura(itakura_max_slope, n_channels, length_pair):
    """Test admissibility and envelope parity for Itakura parallelograms."""
    rng = np.random.default_rng(7)
    n_x, n_y = length_pair

    for _ in range(5):
        if n_channels == 0:
            x = rng.normal(size=n_x)
            y = rng.normal(size=n_y)
        else:
            x = rng.normal(size=(n_channels, n_x))
            y = rng.normal(size=(n_channels, n_y))

        lb = lb_keogh(x, y, itakura_max_slope=itakura_max_slope)
        env = dtw_envelope(y, itakura_max_slope=itakura_max_slope, query_length=n_x)
        lb_env = lb_keogh(x, envelope=env)
        dtw = dtw_distance(x, y, itakura_max_slope=itakura_max_slope)

        assert lb == lb_env
        assert lb >= 0.0
        assert lb <= dtw + 1e-12


def test_lb_keogh_special_series_and_identity():
    """Test identical, constant, trending, and anti-correlated series."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=30)
    assert lb_keogh(x, x, window=0.1) == 0.0
    assert lb_keogh(x, x) == 0.0

    t = np.linspace(0.0, 5.0, 30)
    pairs = [
        (np.full(30, 3.0), np.full(30, 3.0)),
        (np.full(30, 1.0), np.full(30, 5.0)),
        (t, -t),
        (np.sin(t), np.sin(t + 1.0)),
    ]
    for a, b in pairs:
        lb = lb_keogh(a, b, window=0.15)
        dtw = dtw_distance(a, b, window=0.15)
        assert 0.0 <= lb <= dtw + 1e-12


def test_lb_keogh_precomputed_envelope_equivalence():
    """Test precomputed envelope matches direct computation."""
    rng = np.random.default_rng(9)
    x = rng.normal(size=(2, 20))
    y = rng.normal(size=(2, 16))
    env = dtw_envelope(y, window=0.2, query_length=x.shape[1])

    direct = lb_keogh(x, y, window=0.2)
    from_env = lb_keogh(x, envelope=env)

    assert direct == from_env


@pytest.mark.parametrize(
    "kwargs",
    [
        {"y": np.arange(5, dtype=float)},
        {"window": 0.2},
        {"itakura_max_slope": 0.5},
        {"y": np.arange(5, dtype=float), "window": 0.2},
        {"y": np.arange(5, dtype=float), "itakura_max_slope": 0.5},
        {"window": 0.2, "itakura_max_slope": 0.5},
        {
            "y": np.arange(5, dtype=float),
            "window": 0.2,
            "itakura_max_slope": 0.5,
        },
    ],
)
def test_lb_keogh_envelope_rejects_conflicting_args(kwargs):
    """Test passing envelope with y, window, or itakura_max_slope raises ValueError."""
    x = np.arange(5, dtype=float)
    env = dtw_envelope(x, window=0.2)

    with pytest.raises(ValueError, match="envelope cannot be combined"):
        lb_keogh(x, envelope=env, **kwargs)


def test_lb_keogh_rejects_inverted_envelope():
    """Test passing (lower, upper) instead of (upper, lower) raises ValueError."""
    x = np.array([1.0, 5.0, 2.0, 3.0, 2.0])
    y = np.array([2.0, 2.0, 6.0, 1.0, 3.0])
    upper, lower = dtw_envelope(y, window=0.2)

    with pytest.raises(ValueError, match="must not exceed upper"):
        lb_keogh(x, envelope=(lower, upper))


def test_lb_keogh_multivariate_large_scale_no_false_dismissal():
    """Test per-timepoint channel accumulation matches dtw_distance rounding."""
    x = np.array([[1e8, 1.75, 1.75], [0.0, 1.75, 1.75]])
    y = np.zeros_like(x)
    z = np.array([[1e8, 3.0, 2.0], [0.0, 1.0, 0.0]])

    best = dtw_distance(z, y, window=0.0)
    lb = lb_keogh(x, y, window=0.0, best_so_far=best)
    actual = dtw_distance(x, y, window=0.0)

    assert lb == actual
    assert lb <= best


def test_lb_keogh_early_abandoning():
    """Test best_so_far stops early while remaining a valid lower bound."""
    assert lb_keogh(np.full(5, 3.0), np.zeros(5), window=0.0, best_so_far=10.0) == 18.0

    rng = np.random.default_rng(5)
    x = rng.normal(size=50) + 10.0
    y = rng.normal(size=50)

    full_lb = lb_keogh(x, y, window=0.1)
    dtw = dtw_distance(x, y, window=0.1)
    threshold = full_lb * 0.25
    assert threshold > 0.0

    abandoned = lb_keogh(x, y, window=0.1, best_so_far=threshold)
    assert abandoned > threshold
    assert abandoned <= full_lb + 1e-12
    assert abandoned <= dtw + 1e-12

    not_abandoned = lb_keogh(x, y, window=0.1, best_so_far=full_lb + 1.0)
    assert not_abandoned == full_lb


def test_lb_keogh_dtypes_and_non_contiguous():
    """Test float32, float64, integer inputs, and non-contiguous slices."""
    rng = np.random.default_rng(11)
    x64 = rng.normal(size=40)
    y64 = rng.normal(size=40)

    lb64 = lb_keogh(x64, y64, window=0.1)
    lb32 = lb_keogh(x64.astype(np.float32), y64.astype(np.float32), window=0.1)
    assert_allclose(lb32, lb64, rtol=1e-5)

    env32 = dtw_envelope(y64.astype(np.float32), window=0.1)
    assert env32[0].dtype == np.float32
    assert env32[1].dtype == np.float32

    x_int = np.array([1, 5, 2, 3, 2], dtype=np.int64)
    y_int = np.array([2, 2, 6, 1, 3], dtype=np.int64)
    assert lb_keogh(x_int, y_int, window=0.2) == pytest.approx(1.0)

    x_nc = x64[::2]
    y_nc = y64[1::2]
    assert not x_nc.flags["C_CONTIGUOUS"]
    assert lb_keogh(x_nc, y_nc, window=0.1) == lb_keogh(
        np.ascontiguousarray(x_nc), np.ascontiguousarray(y_nc), window=0.1
    )


def test_empty_band_row_contributes_zero():
    """Test empty band rows produce (-inf, +inf) envelope and 0 contribution."""
    y = np.array([[1.0, 2.0, 3.0]])
    x = np.array([[10.0, 20.0, 30.0]])
    j_start = np.array([0, 2, 2], dtype=np.int32)
    j_end = np.array([1, 2, 3], dtype=np.int32)

    upper, lower = _compute_envelope_2d(y, j_start, j_end)
    assert upper[0, 1] == np.inf
    assert lower[0, 1] == -np.inf
    assert _lb_keogh_from_envelope_2d(x, upper, lower, np.inf) == pytest.approx(
        (10.0 - 1.0) ** 2 + (30.0 - 3.0) ** 2
    )


def test_lb_keogh_1nn_pruning_matches_brute_force():
    """Test pruned 1-NN search matches brute-force DTW with 0 false dismissals."""
    rng = np.random.default_rng(2026)
    window = 0.1
    db = rng.normal(size=(40, 60))
    db[:10] += 5.0
    db[10:20] -= 5.0
    db[20:30] += 10.0
    queries = rng.normal(size=(8, 60))
    queries[::2] += 5.0

    pruned_total = 0
    for q in queries:
        env = dtw_envelope(q, window=window)

        bf_dists = [dtw_distance(q, s, window=window) for s in db]
        bf_idx = int(np.argmin(bf_dists))
        bf_dist = bf_dists[bf_idx]

        best_idx = -1
        best_dist = np.inf
        for idx, s in enumerate(db):
            if lb_keogh(s, envelope=env, best_so_far=best_dist) > best_dist:
                pruned_total += 1
                continue
            d = dtw_distance(s, q, window=window)
            if d < best_dist:
                best_dist = d
                best_idx = idx

        assert best_idx == bf_idx
        assert best_dist == pytest.approx(bf_dist)

    assert pruned_total > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": -0.1},
        {"window": 1.1},
        {"window": np.nan},
        {"window": True},
        {"itakura_max_slope": 0.0},
        {"itakura_max_slope": -0.2},
        {"itakura_max_slope": 1.1},
        {"itakura_max_slope": np.nan},
        {"itakura_max_slope": True},
        {"itakura_max_slope": 0.01},
    ],
)
def test_invalid_band_params_raise(kwargs):
    """Test invalid window and Itakura parameters raise ValueError."""
    x = np.arange(10, dtype=float)
    y = np.arange(10, dtype=float)

    with pytest.raises(ValueError):
        dtw_envelope(y, **kwargs)
    with pytest.raises(ValueError):
        lb_keogh(x, y, **kwargs)


def test_invalid_inputs_raise():
    """Test invalid shapes, missing args, and short Itakura series raise ValueError."""
    x = np.arange(5, dtype=float)
    y = np.arange(5, dtype=float)

    with pytest.raises(ValueError, match="Either y or envelope"):
        lb_keogh(x)
    with pytest.raises(ValueError, match="1D or 2D"):
        dtw_envelope(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="non-empty"):
        dtw_envelope(np.array([]))
    with pytest.raises(ValueError, match="query_length"):
        dtw_envelope(y, query_length=0)
    with pytest.raises(ValueError, match="query_length"):
        dtw_envelope(y, query_length=True)
    with pytest.raises(ValueError, match="at least 3"):
        lb_keogh(np.array([1.0, 2.0]), np.array([1.0, 2.0]), itakura_max_slope=0.5)
    with pytest.raises(ValueError, match="same number of dimensions and channels"):
        lb_keogh(np.ones((2, 5)), np.ones((3, 5)))
    with pytest.raises(ValueError, match="same number of dimensions and channels"):
        lb_keogh(x, y.reshape(1, -1))
    with pytest.raises(ValueError, match="envelope must be a"):
        lb_keogh(x, envelope=(y,))
    with pytest.raises(ValueError, match="same shape"):
        lb_keogh(x, envelope=(np.ones(5), np.ones(4)))
    with pytest.raises(ValueError, match="does not match x shape"):
        lb_keogh(x, envelope=(np.ones(6), np.ones(6)))
