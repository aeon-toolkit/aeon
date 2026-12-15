"""Tests for the random shapelet transform."""

import pytest
from numpy.testing import assert_allclose, assert_array_equal

from aeon.testing.data_generation import (
    make_example_3d_numpy,
    make_example_3d_numpy_list,
)
from aeon.transformations.collection.shapelet_based import RandomShapeletTransform
from aeon.transformations.collection.shapelet_based._shapelet_transform import (
    _DIST,
    _VALUES,
)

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


def test_is_self_similar_half_open_overlap():
    """_is_self_similar uses half-open [start, start + length) overlap."""
    from aeon.transformations.collection.shapelet_based._shapelet_transform import (
        _is_self_similar,
    )

    # tuple layout: (quality, length, start, channel, case, class, cache_idx)
    base = (1.0, 3, 0, 0, 0, 0, -1)  # indices [0, 3) -> 0, 1, 2
    touching = (1.0, 3, 3, 0, 0, 0, -1)  # indices [3, 6) -> 3, 4, 5
    one_point = (1.0, 3, 2, 0, 0, 0, -1)  # indices [2, 5) -> overlaps at 2
    outer = (1.0, 6, 0, 0, 0, 0, -1)  # indices [0, 6)
    inner = (1.0, 2, 2, 0, 0, 0, -1)  # indices [2, 4) nested inside outer
    diff_channel = (1.0, 3, 0, 1, 0, 0, -1)
    diff_case = (1.0, 3, 0, 0, 1, 0, -1)

    for s1, s2, expected in [
        (base, touching, False),
        (base, one_point, True),
        (outer, inner, True),
        (base, diff_channel, False),
        (base, diff_case, False),
    ]:
        assert _is_self_similar(s1, s2) is expected
        assert _is_self_similar(s2, s1) is expected
