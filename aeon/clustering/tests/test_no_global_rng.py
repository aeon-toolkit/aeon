"""Regression tests ensuring clusterers do not retain the global NumPy RNG."""

import types
from functools import partial

import numpy as np
import pytest

from aeon.clustering import (
    KASBA,
    ElasticSOM,
    KShape,
    TimeSeriesCLARA,
    TimeSeriesCLARANS,
    TimeSeriesKMeans,
    TimeSeriesKMedoids,
)


def _assert_no_global_rng(obj, path="estimator", seen=None):
    """Recursively verify that obj holds no reference to np.random.mtrand._rand."""
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return
    seen.add(obj_id)

    assert obj is not np.random.mtrand._rand, (
        f"Retained reference to global np.random.mtrand._rand at {path}"
    )

    if isinstance(obj, (type, types.ModuleType)):
        return

    if isinstance(obj, partial):
        _assert_no_global_rng(obj.args, f"{path}.args", seen)
        _assert_no_global_rng(obj.keywords, f"{path}.keywords", seen)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_global_rng(v, f"{path}[{k!r}]", seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for i, item in enumerate(obj):
            _assert_no_global_rng(item, f"{path}[{i}]", seen)
    elif isinstance(getattr(obj, "__dict__", None), dict):
        for k, v in obj.__dict__.items():
            _assert_no_global_rng(v, f"{path}.{k}", seen)


@pytest.mark.parametrize(
    "estimator",
    [
        KShape(n_clusters=2, n_init=1),
        TimeSeriesKMedoids(n_clusters=2, n_init=1, init="random"),
        TimeSeriesKMedoids(n_clusters=2, n_init=1, init="kmedoids++"),
        TimeSeriesKMedoids(n_clusters=2, n_init=1, init="build"),
        TimeSeriesCLARANS(n_clusters=2, n_init=1, init="random"),
        TimeSeriesCLARA(n_clusters=2, n_init=1, n_samples=6, n_sampling_iters=2),
        TimeSeriesKMeans(
            n_clusters=2, n_init=1, init="random", averaging_method="mean"
        ),
        TimeSeriesKMeans(
            n_clusters=2,
            n_init=1,
            init="kmeans++",
            averaging_method="ba",
            distance="dtw",
            max_iter=2,
        ),
        KASBA(n_clusters=2, max_iter=2),
        ElasticSOM(n_clusters=2, num_iterations=2, init="random"),
    ],
)
def test_clusterers_do_not_retain_global_rng(estimator):
    """Fitted clusterers with random_state=None must not store global RNG."""
    X = np.random.RandomState(0).randn(10, 2, 12)
    estimator.fit(X)
    _assert_no_global_rng(estimator, estimator.__class__.__name__)
