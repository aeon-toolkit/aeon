"""Tests for the PULSAR transformer."""

import numpy as np
import pytest

from aeon.testing.data_generation import make_example_3d_numpy
from aeon.transformations.collection.interval_based import PULSARTransformer
from aeon.transformations.collection.interval_based._pulsar import (
    _fisher_scores,
    _interval_configurations,
    _local_statistic_sequences,
    _partitions,
    _pool_partitions,
    _remove_periodogram_noise,
)
from aeon.utils.validation._dependencies import _check_soft_dependencies

# PULSARTransformer requires statsmodels (autoregressive representation); the tests
# of the numba helpers below do not.
requires_statsmodels = pytest.mark.skipif(
    not _check_soft_dependencies("statsmodels", severity="none"),
    reason="skip test if required soft dependency not available",
)


@requires_statsmodels
def test_pulsar_default_parameters():
    """Default parameters, with all four representations, give consistent output."""
    X, y = make_example_3d_numpy(n_cases=12, n_timepoints=40, random_state=0)
    pulsar = PULSARTransformer(random_state=0)
    Xt = pulsar.fit_transform(X, y)

    assert Xt.shape == (12, pulsar.n_features_out_)
    assert len(pulsar.feature_info_) == pulsar.n_features_out_
    assert np.all(np.isfinite(Xt))
    np.testing.assert_allclose(pulsar.transform(X), Xt)
    representations = {f["representation"] for f in pulsar.feature_info_}
    assert representations == {
        "original",
        "derivative",
        "periodogram",
        "autoregressive",
    }


@requires_statsmodels
def test_pulsar_feature_info_matches_values():
    """A described feature can be recomputed from its description."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=1)
    pulsar = PULSARTransformer(representations=["original"], random_state=0)
    Xt = pulsar.fit_transform(X, y)

    for col, info in enumerate(pulsar.feature_info_):
        if "index" in info:
            expected = X[:, 0, info["index"]]
        elif info["local_statistic"] == "mean" and info["pooling_operator"] == "max":
            n_segments = 30 - (info["interval_length"] - 1) * info["dilation"]
            means = np.stack(
                [
                    X[
                        :,
                        0,
                        j : j + info["interval_length"] * info["dilation"] : info[
                            "dilation"
                        ],
                    ].mean(axis=1)
                    for j in range(n_segments)
                ],
                axis=1,
            )
            expected = means[:, info["start"] : info["end"]].max(axis=1)
        else:
            continue
        np.testing.assert_allclose(Xt[:, col], expected, rtol=1e-5, atol=1e-5)


@requires_statsmodels
def test_pulsar_string_labels_and_selection():
    """String labels work and selection_ratio controls the candidate features."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=0)
    y = np.array(["a", "b"])[y]
    params = dict(representations=["original"], random_state=0)

    no_selection = PULSARTransformer(selection_ratio=0, **params).fit(X, y)
    assert all(f.get("level") == 0 for f in no_selection.feature_info_)

    global_only = PULSARTransformer(depth=1, selection_ratio=0, **params).fit(X, y)
    assert global_only.n_features_out_ == no_selection.n_features_out_

    everything = PULSARTransformer(selection_ratio=1, **params).fit(X, y)
    assert {"index" in f for f in everything.feature_info_} == {True, False}
    assert everything.n_features_out_ > no_selection.n_features_out_


@requires_statsmodels
def test_pulsar_random_state():
    """The same random_state gives the same features."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=0)
    params = dict(representations=["original", "derivative"])
    Xt1 = PULSARTransformer(random_state=3, **params).fit_transform(X, y)
    Xt2 = PULSARTransformer(random_state=3, **params).fit_transform(X, y)
    np.testing.assert_array_equal(Xt1, Xt2)


@requires_statsmodels
@pytest.mark.parametrize(
    "params",
    [
        {"representations": ["fourier"]},
        {"representations": ["original", "original"]},
        {"local_statistics": []},
        {"local_statistics": ["mean", "mean"]},
        {"pooling_operators": ["mode"]},
        {"pooling_operators": ["max", "max"]},
        {"interval_lengths": []},
        {"interval_lengths": [1, 5]},
        {"interval_lengths": [7, 7]},
        {"max_dilation": 0},
        {"depth": 0},
        {"n_pooling_operators": 0},
        {"selection_ratio": 1.5},
    ],
)
def test_pulsar_invalid_parameters(params):
    """Invalid parameters raise a ValueError."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=0)
    with pytest.raises(ValueError):
        PULSARTransformer(**params).fit(X, y)


@requires_statsmodels
def test_pulsar_no_features():
    """An error is raised when no features can be extracted."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=6, random_state=0)
    params = dict(representations=["original"], interval_lengths=[7])
    with pytest.raises(ValueError, match="No features were extracted"):
        PULSARTransformer(selection_ratio=0, **params).fit(X, y)
    # Only raw values
    pulsar = PULSARTransformer(selection_ratio=1, **params).fit(X, y)
    assert pulsar.n_features_out_ == 6


@requires_statsmodels
@pytest.mark.parametrize("dtype", ["uint8", "int64", "float16", "float32"])
def test_pulsar_input_dtype(dtype):
    """The features do not depend on the data type of the input."""
    rng = np.random.RandomState(0)
    X = rng.randint(0, 100, size=(10, 1, 30))
    y = np.repeat([0, 1], 5)
    params = dict(interval_lengths=[7], max_dilation=2, depth=2, random_state=0)
    expected = PULSARTransformer(**params).fit_transform(X.astype(np.float64), y)
    Xt = PULSARTransformer(**params).fit_transform(X.astype(dtype), y)
    np.testing.assert_array_equal(Xt, expected)


def test_pulsar_remove_periodogram_noise():
    """Rounding error is removed, whatever the mean of the series."""
    X = np.array([[[1e-15, 2.0, 1e-3, 1e-7]], [[1e6, 2.0, 1e-3, 1e-7]]])
    expected = np.array([[[0.0, 2.0, 1e-3, 0.0]], [[1e6, 2.0, 1e-3, 0.0]]])
    np.testing.assert_array_equal(_remove_periodogram_noise(X), expected)


def test_pulsar_helpers():
    """Interval configurations, partitions, local statistics and Fisher score."""
    assert _interval_configurations(50, [7, 9, 11], 16) == [
        (7, 1),
        (7, 2),
        (7, 4),
        (7, 8),
        (9, 1),
        (9, 2),
        (9, 4),
        (11, 1),
        (11, 2),
        (11, 4),
    ]
    assert _interval_configurations(50, [7], 2) == [(7, 1), (7, 2)]
    assert _interval_configurations(5, [7], 16) == []
    assert _partitions(10, 4) == [(0, 3), (3, 6), (6, 8), (8, 10)]

    rng = np.random.RandomState(0)
    Z = rng.normal(size=(3, 20))
    V = _local_statistic_sequences(Z, 4, 3, np.ones(7, dtype=np.bool_))
    window = Z[:, 2:14:3]
    t = np.arange(4)
    np.testing.assert_allclose(V[:, 0, 2], window.mean(axis=1))
    np.testing.assert_allclose(V[:, 1, 2], window.std(axis=1))
    np.testing.assert_allclose(V[:, 2, 2], np.polyfit(t, window.T, 1)[0])
    np.testing.assert_allclose(V[:, 3, 2], window.min(axis=1))
    np.testing.assert_allclose(V[:, 4, 2], window.max(axis=1))

    X = np.array([[0.0, 5.0], [0.1, 5.0], [1.0, 5.0], [1.1, 5.0]])
    scores = _fisher_scores(X, np.array([0, 0, 1, 1]))
    # Sample variance of each class: 0.005, class means 0.5 from the overall mean
    np.testing.assert_allclose(scores, [0.25 / 0.005, 0])
    # A class with a single case has the minimum standard deviation
    scores = _fisher_scores(np.array([[0.0], [1.0]]), np.array([0, 1]))
    np.testing.assert_allclose(scores, [0.25 / 1e-8])


def _histogram_quartiles(x, n_bins=64):
    """Compute the histogram quartiles of the original implementation."""
    lowest, highest = x.min(), x.max()
    if lowest == highest:
        return lowest, lowest, lowest
    width = (highest - lowest) / n_bins
    bins = np.minimum(((x - lowest) / width).astype(int), n_bins - 1)
    cumulative = np.cumsum(np.bincount(bins, minlength=n_bins))
    return tuple(
        lowest + (np.argmax(cumulative >= len(x) * q) + 0.5) * width
        for q in (0.25, 0.5, 0.75)
    )


def test_pulsar_median_iqr():
    """Median and IQR match the original's histogram approximation."""
    rng = np.random.RandomState(0)
    Z = rng.normal(size=(3, 40))
    Z[1, :] = 2.0  # constant series
    V = _local_statistic_sequences(Z, 7, 2, np.ones(7, dtype=np.bool_))
    # spec rows: (statistic, start, end, operator, level), operators 1 and 5 are
    # the median and the IQR
    specs = np.array([[0, 0, 28, 1, 0], [0, 3, 17, 5, 1]], dtype=np.int64)
    pooled = _pool_partitions(V, specs)

    for i in range(3):
        window = Z[i, 5:19:2]
        means = V[i, 0]
        q1, med, q3 = _histogram_quartiles(window)
        p1, _, p3 = _histogram_quartiles(means[3:17])
        expected = [_histogram_quartiles(means)[1], p3 - p1]
        np.testing.assert_allclose(V[i, 5, 5], q3 - q1, atol=1e-10)
        np.testing.assert_allclose(V[i, 6, 5], med, atol=1e-10)
        np.testing.assert_allclose(pooled[i], expected, rtol=1e-5, atol=1e-6)
