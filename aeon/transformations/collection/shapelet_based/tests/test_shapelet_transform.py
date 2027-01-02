"""Tests for the random shapelet transform."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from aeon.testing.data_generation import (
    make_example_3d_numpy,
    make_example_3d_numpy_list,
)
from aeon.transformations.collection.shapelet_based import RandomShapeletTransform
from aeon.transformations.collection.shapelet_based._shapelet_transform import (
    _CHANNEL,
    _DIST,
    _VALUES,
    _online_shapelet_distance,
)
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD, z_normalise_series

_N_CASES = 12
_N_CHANNELS = 2
_N_CLASSES = 2
_N_TIMEPOINTS = 22
_MIN_UNEQUAL_TIMEPOINTS = 20
_N_JOBS = 2
_DATA_PARAMS = {
    "n_cases": _N_CASES,
    "n_channels": _N_CHANNELS,
    "n_labels": _N_CLASSES,
    "random_state": 0,
}
_RST_TEST_PARAMS = {
    "n_shapelet_samples": 20,
    "max_shapelets": 6,
    "batch_size": 10,
    "random_state": 0,
}


def _assert_same_shapelets(first, second):
    """Assert that two fitted transforms retained identical shapelets."""
    assert [shapelet[:_VALUES] for shapelet in first.shapelets] == [
        shapelet[:_VALUES] for shapelet in second.shapelets
    ]
    for first_shapelet, second_shapelet in zip(first.shapelets, second.shapelets):
        assert_array_equal(first_shapelet[_VALUES], second_shapelet[_VALUES])


def test_fit_transform_matches_fit_without_stale_distance_indices():
    """Fit-transform caching should not change fitted state or retain cache indices."""
    X, y = make_example_3d_numpy(n_timepoints=_N_TIMEPOINTS, **_DATA_PARAMS)
    cached_transformer = RandomShapeletTransform(**_RST_TEST_PARAMS)
    fitted_transformer = RandomShapeletTransform(**_RST_TEST_PARAMS).fit(X, y)

    fit_transformed = cached_transformer.fit_transform(X, y)

    assert all(shapelet[_DIST] == -1 for shapelet in cached_transformer.shapelets)
    _assert_same_shapelets(cached_transformer, fitted_transformer)
    assert_allclose(
        fit_transformed,
        cached_transformer.transform(X),
        rtol=1e-12,
        atol=1e-12,
    )


def test_identical_shapelets_are_only_removed_within_a_channel():
    """Keep distinct channel features and reuse the right cached distances."""
    a = [0.0, 2.0, 0.0, 2.0]
    b = [2.0, 0.0, 2.0, 0.0]
    X = np.array([[a, b], [b, a], [b, a], [a, b], [b, b], [b, b]])
    y = np.array([0, 1, 1, 0, 0, 1])
    # The three full-length samples are a on channel 0, then a on channel 1
    # from two different cases. Only the last two are duplicates.
    transformer = RandomShapeletTransform(
        n_shapelet_samples=3, min_shapelet_length=4, random_state=0
    )

    cached = transformer.fit_transform(X, y)

    channels = [s[_CHANNEL] for s in transformer.shapelets]
    assert sorted(channels) == [0, 1]
    assert_allclose(cached[:, channels.index(0)], [0, 4, 4, 0, 4, 4])
    assert_allclose(cached[:, channels.index(1)], [4, 0, 0, 4, 4, 4])
    assert_allclose(cached, transformer.transform(X))


def test_refit_with_no_shapelets_discards_previous_shapelets():
    """Refitting with no candidates should discard previously retained shapelets."""
    X, y = make_example_3d_numpy(n_timepoints=_N_TIMEPOINTS, **_DATA_PARAMS)
    transformer = RandomShapeletTransform(**_RST_TEST_PARAMS).fit(X, y)
    assert len(transformer.shapelets) > 0

    transformer.set_params(n_shapelet_samples=0).fit(X, y)

    assert transformer.shapelets == []
    assert transformer.transform(X).shape == (_N_CASES, 0)


def test_unequal_length_fit_with_process_backend():
    """Process and thread fitting should match on unequal-length input."""
    X, y = make_example_3d_numpy_list(
        min_n_timepoints=_MIN_UNEQUAL_TIMEPOINTS,
        max_n_timepoints=_N_TIMEPOINTS,
        **_DATA_PARAMS,
    )

    threaded_transformer = RandomShapeletTransform(
        n_jobs=_N_JOBS, parallel_backend="threading", **_RST_TEST_PARAMS
    )
    threaded = threaded_transformer.fit_transform(X, y)
    process_transformer = RandomShapeletTransform(
        n_jobs=_N_JOBS, parallel_backend="loky", **_RST_TEST_PARAMS
    )
    process = process_transformer.fit_transform(X, y)

    assert_array_equal(process, threaded)
    _assert_same_shapelets(process_transformer, threaded_transformer)


@pytest.mark.parametrize(
    ("data_generator", "timepoint_params"),
    [
        (make_example_3d_numpy, {"n_timepoints": _N_TIMEPOINTS}),
        (
            make_example_3d_numpy_list,
            {
                "min_n_timepoints": _MIN_UNEQUAL_TIMEPOINTS,
                "max_n_timepoints": _N_TIMEPOINTS,
            },
        ),
    ],
)
def test_transform_with_process_backend(data_generator, timepoint_params):
    """Process and thread backends should produce the same transform."""
    X, y = data_generator(**timepoint_params, **_DATA_PARAMS)

    transformer = RandomShapeletTransform(
        n_jobs=_N_JOBS,
        parallel_backend="threading",
        **_RST_TEST_PARAMS,
    ).fit(X, y)

    threaded = transformer.transform(X)
    transformer.parallel_backend = "loky"
    process = transformer.transform(X)

    assert_array_equal(process, threaded)


@pytest.mark.parametrize("verbose", [0, 1, 2])
def test_fit_verbosity_levels(verbose, capsys):
    """RST verbosity controls summary and per-batch fit progress."""
    X, y = make_example_3d_numpy(n_timepoints=_N_TIMEPOINTS, **_DATA_PARAMS)
    transformer = RandomShapeletTransform(verbose=verbose, **_RST_TEST_PARAMS)

    transformer.fit(X, y)
    output = capsys.readouterr().out

    if verbose == 0:
        assert output == ""
    else:
        assert "[RandomShapeletTransform] Starting fit: mode=fixed" in output
        assert "[RandomShapeletTransform] Finished fit: extracted=20/20" in output
        if verbose == 1:
            assert "[RandomShapeletTransform] Progress: extracted=" in output
            assert "[RandomShapeletTransform] Batch " not in output
        else:
            assert "[RandomShapeletTransform] Batch 1: extracted=10/20" in output
            assert "estimated_remaining=" in output


@pytest.mark.parametrize(
    ("time_limit_in_minutes", "formatted_limit"),
    [(1, "1m 0s"), (2, "2m 0s"), (120, "2h 0m")],
)
def test_contract_verbosity_reports_remaining_time(
    time_limit_in_minutes, formatted_limit, capsys
):
    """RST level-two output reports short and long fit contracts."""
    X, y = make_example_3d_numpy(n_timepoints=_N_TIMEPOINTS, **_DATA_PARAMS)
    transformer = RandomShapeletTransform(
        verbose=2,
        time_limit_in_minutes=time_limit_in_minutes,
        contract_max_n_shapelet_samples=10,
        **_RST_TEST_PARAMS,
    )

    transformer.fit(X, y)
    output = capsys.readouterr().out

    assert f"time_limit={formatted_limit}" in output
    assert "[RandomShapeletTransform] Batch 1: extracted=10/10" in output
    assert "contract_remaining=" in output
    assert "projected_total~" in output


@pytest.mark.parametrize(
    ("time_limit_in_minutes", "reports_progress"),
    [(0.0005, True), (120, False)],
)
def test_contract_level_one_progress_is_rate_limited(
    time_limit_in_minutes, reports_progress, capsys
):
    """RST level one reports contract progress only after a budget interval."""
    X, y = make_example_3d_numpy(n_timepoints=_N_TIMEPOINTS, **_DATA_PARAMS)
    transformer = RandomShapeletTransform(
        n_shapelet_samples=100,
        max_shapelets=6,
        batch_size=100,
        random_state=0,
        verbose=1,
        time_limit_in_minutes=time_limit_in_minutes,
        contract_max_n_shapelet_samples=100,
    )

    transformer.fit(X, y)
    output = capsys.readouterr().out

    assert (
        "[RandomShapeletTransform] Progress: extracted=100/100" in output
    ) is reports_progress
    assert "[RandomShapeletTransform] Batch " not in output


def _brute_force_shapelet_distance(series, shapelet):
    """Compute reference z-normalised subsequence distance without rolling variance."""
    length = len(shapelet)
    best_dist = np.inf
    for pos in range(len(series) - length + 1):
        window = series[pos : pos + length]
        norm_sub = z_normalise_series(window - window[0])
        dist = float(np.sum((shapelet - norm_sub) ** 2))
        if dist < best_dist:
            best_dist = dist
    return 0.0 if best_dist == 0.0 else best_dist / length


@pytest.mark.parametrize("offset", [1e3, 1e5, -1e5, 1e8])
def test_online_shapelet_distance_additive_offset_invariance(offset):
    """Adding a large constant offset should not destabilise shapelet distance."""
    rng = np.random.RandomState(0)
    series = rng.normal(scale=1e-5, size=100)
    position = 30
    length = 20
    shapelet = z_normalise_series(series[position : position + length])
    sorted_indices = np.argsort(np.abs(shapelet))[::-1].astype(np.int32)

    base_distance = _online_shapelet_distance(
        series, shapelet, sorted_indices, position, length
    )
    shifted_series = series + offset
    shifted_distance = _online_shapelet_distance(
        shifted_series, shapelet, sorted_indices, position, length
    )
    expected_shifted = _brute_force_shapelet_distance(shifted_series, shapelet)

    assert_allclose(shifted_distance, expected_shifted, rtol=1e-12, atol=1e-12)
    assert_allclose(shifted_distance, base_distance, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 1e6, -1e6])
@pytest.mark.parametrize("position", [0, 35, 80])
def test_online_shapelet_distance_matches_brute_force(offset, position):
    """Rolling distance matches brute-force z-normalised distance across windows."""
    rng = np.random.RandomState(42)
    series = rng.normal(scale=1e-4, size=100) + offset
    length = 20
    shapelet = z_normalise_series(rng.normal(size=length))
    sorted_indices = np.argsort(np.abs(shapelet))[::-1].astype(np.int32)

    actual = _online_shapelet_distance(
        series, shapelet, sorted_indices, position, length
    )
    expected = _brute_force_shapelet_distance(series, shapelet)

    assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_online_shapelet_distance_flat_and_nearly_flat_windows():
    """Flat and nearly flat high-offset windows return finite, accurate distances."""
    rng = np.random.RandomState(0)
    length = 20
    shapelet = z_normalise_series(rng.normal(size=length))
    sorted_indices = np.argsort(np.abs(shapelet))[::-1].astype(np.int32)
    expected_flat_dist = float(np.mean(shapelet * shapelet))

    # Completely flat high-offset series
    flat_series = np.full(60, 1e8)
    dist_flat = _online_shapelet_distance(
        flat_series, shapelet, sorted_indices, 20, length
    )
    assert np.isfinite(dist_flat)
    assert_allclose(dist_flat, expected_flat_dist, rtol=1e-12, atol=1e-12)

    # Nearly flat series with representable variation below std threshold
    nearly_flat_series = 1e3 + np.tile([1e-9, -1e-9], 30)
    assert 0 < np.std(nearly_flat_series) < AEON_NUMBA_STD_THRESHOLD
    dist_nearly_flat = _online_shapelet_distance(
        nearly_flat_series, shapelet, sorted_indices, 20, length
    )
    assert np.isfinite(dist_nearly_flat)
    assert_allclose(dist_nearly_flat, expected_flat_dist, rtol=1e-12, atol=1e-12)

    # Mostly flat high-offset series with one non-flat segment matching the shapelet
    mixed_series = np.full(80, 1e8)
    mixed_series[50 : 50 + length] += shapelet * 1e-3
    dist_mixed = _online_shapelet_distance(
        mixed_series, shapelet, sorted_indices, 10, length
    )
    expected_mixed = _brute_force_shapelet_distance(mixed_series, shapelet)
    assert_allclose(dist_mixed, expected_mixed, rtol=1e-8, atol=1e-8)


def test_online_shapelet_distance_outlier_spike_and_step_shift():
    """Outliers, mid-series spikes, and step shifts do not corrupt rolling sums."""
    shapelet = np.array([1.0, -1.0, 1.0, -1.0])
    length = len(shapelet)
    sorted_indices = np.argsort(np.abs(shapelet))[::-1].astype(np.int32)

    # Outlier at initial reference position (traversing right and traversing left)
    outlier_right = np.array([1e8, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0])
    assert_allclose(
        _online_shapelet_distance(outlier_right, shapelet, sorted_indices, 0, length),
        0.0,
        atol=1e-12,
    )
    outlier_left = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1e8])
    assert_allclose(
        _online_shapelet_distance(
            outlier_left, shapelet, sorted_indices, len(outlier_left) - length, length
        ),
        0.0,
        atol=1e-12,
    )

    # Mid-series spike entering and leaving the rolling window
    spike_series = np.r_[np.zeros(5), 1e8, shapelet]
    assert_allclose(
        _online_shapelet_distance(spike_series, shapelet, sorted_indices, 0, length),
        0.0,
        atol=1e-12,
    )

    # Large step shift into the matching subsequence
    step_series = np.r_[np.zeros(5), 1e8 + shapelet]
    assert_allclose(
        _online_shapelet_distance(step_series, shapelet, sorted_indices, 0, length),
        0.0,
        atol=1e-12,
    )


def test_online_shapelet_distance_no_fastmath_reassociation():
    """High-offset centring is preserved under JIT without reassociation loss."""
    offset = 1e10
    x = np.array([0.0, 0.0, 0.0, 2 * np.spacing(offset)])
    shapelet = z_normalise_series(x)
    sorted_indices = np.argsort(np.abs(shapelet))[::-1].astype(np.int32)

    dist = _online_shapelet_distance(
        x + offset, shapelet, sorted_indices, 0, len(shapelet)
    )
    assert_allclose(dist, 0.0, atol=1e-12)
