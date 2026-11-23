"""Tests for ElasticEnsemble."""

import numpy as np
import pytest

from aeon.classification.distance_based import (
    ElasticEnsemble,
    KNeighborsTimeSeriesClassifier,
)
from aeon.datasets import load_unit_test

DISTANCE = [
    "dtw",
    "ddtw",
    "wdtw",
    "wddtw",
    "lcss",
    "erp",
    "msm",
    "euclidean",
    "twe",
]

PARAS = {
    "dtw": {"window"},
    "ddtw": {"window"},
    "wdtw": {"g"},
    "wddtw": {"g"},
    "lcss": {"epsilon", "window"},
    "erp": {"g", "window"},
    "msm": {"c"},
    "euclidean": {},
    "twe": {"nu", "lmbda", "window"},
}
DATA = np.random.random((10, 1, 50))


@pytest.mark.parametrize("dist", DISTANCE)
@pytest.mark.parametrize("data", [None, DATA])
def test_get_100_param_options(dist, data):
    """Test the method to get 100 options per distance function.

    1. Test 100 returned.
    2. Test on specified range.
    """
    if (
        dist == "erp" or dist == "lcss"
    ) and data is None:  # raise exception, LCSS needs
        # train data
        with pytest.raises(ValueError):
            ElasticEnsemble._get_100_param_options(dist, data)
    else:
        paras = ElasticEnsemble._get_100_param_options(dist, data)
        para_values = paras["distance_params"]
        # Check correct number of para combos
        if dist == "euclidean":
            assert len(para_values) == 1
        else:
            assert len(para_values) == 100
        # Check all provided parameters are valid for this distance
        expected_paras = PARAS[dist]
        for p in para_values:
            for ep in expected_paras:
                assert ep in p


def test_proportion_train_in_param_finding():
    """Test proportion in train for parameter finding."""
    X = np.random.random(size=(10, 1, 10))
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    ee = ElasticEnsemble(
        distance_measures=["dtw"], proportion_train_in_param_finding=0.1
    )
    with pytest.raises(
        ValueError, match="should be greater or equal to the number of classes"
    ):
        ee.fit(X, y)
    ee = ElasticEnsemble(
        distance_measures=["ddtw", "wddtw"],
        proportion_train_in_param_finding=0.4,
        verbose=True,
    )
    ee.fit(X, y)
    ee.get_metric_params()
    with pytest.raises(NotImplementedError, match="EE does not currently support:"):
        ElasticEnsemble._get_100_param_options("FOO")


def test_all_distance_measures():
    """Test the 'all' option of the distance_measures parameter."""
    X = np.random.random(size=(10, 1, 10))
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    ee = ElasticEnsemble(distance_measures="all", proportion_train_in_param_finding=0.4)
    ee.fit(X, y)
    distances = list(ee.get_metric_params())
    assert len(distances) == 11
    for distance in ("dtw_full", "ddtw_full"):
        assert ee.get_metric_params()[distance] == "{'window': 1.0}"


def test_ts_quad_distance_measures():
    """Test the 'ts-quad' option of the distance_measures parameter."""
    X = np.random.random(size=(10, 1, 10))
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    ee = ElasticEnsemble(
        distance_measures="ts-quad",
        proportion_train_in_param_finding=0.4,
        proportion_of_param_options=0.1,
    )
    ee.fit(X, y)
    actual_distances = list(ee.get_metric_params())
    preds = ee.predict(X)
    assert len(actual_distances) == 4
    assert isinstance(preds, np.ndarray)
    assert len(preds) == len(X)


def test_elastic_ensemble_unequal_length():
    """Test ElasticEnsemble on unequal length time series."""
    rng = np.random.RandomState(0)
    X = [
        rng.normal(0, 1, (1, 5)),
        rng.normal(0, 1, (1, 7)),
        rng.normal(0, 1, (1, 6)),
        rng.normal(0, 1, (1, 8)),
        rng.normal(5, 1, (1, 5)),
        rng.normal(5, 1, (1, 7)),
        rng.normal(5, 1, (1, 6)),
        rng.normal(5, 1, (1, 8)),
    ]
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    # Test parameter finding with distance requiring train_std (erp)
    ee = ElasticEnsemble(
        distance_measures=["dtw", "erp"],
        proportion_of_param_options=0.05,
        random_state=0,
    )
    ee.fit(X, y)
    preds = ee.predict(X)
    assert len(preds) == len(y)

    # Test subsampling with unequal lengths
    ee_sub = ElasticEnsemble(
        distance_measures=["dtw"],
        proportion_train_in_param_finding=0.5,
        proportion_of_param_options=0.05,
        random_state=0,
    )
    ee_sub.fit(X, y)
    preds_sub = ee_sub.predict(X)
    assert len(preds_sub) == len(y)


def _unequal_length_data(n_cases, seed):
    rng = np.random.RandomState(seed)
    X = [rng.normal(i % 2, 1, (1, rng.randint(10, 20))) for i in range(n_cases)]
    y = np.array([i % 2 for i in range(n_cases)])
    return X, y


@pytest.mark.parametrize(
    "params, unequal",
    [
        # parameter search on the full train set, reused for ensemble weights
        (
            {
                "distance_measures": ["dtw", "ddtw", "msm", "euclidean"],
                "proportion_of_param_options": 1.0,
                "proportion_train_in_param_finding": 1.0,
            },
            False,
        ),
        # FastEE-style subsampled parameter search
        (
            {
                "distance_measures": ["dtw", "ddtw", "wdtw", "euclidean"],
                "proportion_of_param_options": 0.5,
                "proportion_train_in_param_finding": 0.4,
            },
            False,
        ),
        (
            {
                "distance_measures": ["dtw", "ddtw", "erp"],
                "proportion_of_param_options": 0.2,
            },
            True,
        ),
    ],
)
def test_elastic_ensemble_n_jobs_equivalence(params, unequal):
    """Fit and predict results with n_jobs=2 match n_jobs=1."""
    if unequal:
        X_train, y_train = _unequal_length_data(12, 0)
        X_test, _ = _unequal_length_data(8, 1)
    else:
        X_train, y_train = load_unit_test(split="train")
        X_test, _ = load_unit_test(split="test")

    fitted = [
        ElasticEnsemble(n_jobs=n_jobs, random_state=0, **params).fit(X_train, y_train)
        for n_jobs in (1, 2)
    ]
    ee1, ee2 = fitted

    np.testing.assert_array_equal(
        ee1.train_accs_by_classifier_, ee2.train_accs_by_classifier_
    )
    assert ee1.get_metric_params() == ee2.get_metric_params()
    np.testing.assert_array_equal(ee1.predict(X_test), ee2.predict(X_test))
    np.testing.assert_array_equal(ee1.predict_proba(X_test), ee2.predict_proba(X_test))
    assert all(est.n_jobs == 2 for est in ee2.estimators_)

    # n_jobs changed after fit is passed on to the constituent classifiers
    ee1.n_jobs = 2
    np.testing.assert_array_equal(ee1.predict_proba(X_test), ee2.predict_proba(X_test))
    assert all(est.n_jobs == 2 for est in ee1.estimators_)


@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_loo_1nn_correct_matches_knn_loo(unequal, chunked, monkeypatch):
    """Leave-one-out 1-NN helper matches refitting the kNN classifier per case."""
    from aeon.classification.distance_based import _elastic_ensemble as ee_mod
    from aeon.classification.distance_based import _time_series_neighbors as knn_mod

    if unequal:
        X, y = _unequal_length_data(12, 0)
    else:
        X, y = load_unit_test(split="train")

    if chunked:
        monkeypatch.setattr(ee_mod, "_LOO_FULL_MATRIX_BYTES", 0)
        monkeypatch.setattr(knn_mod, "_CHUNK_MEMORY_BYTES", 3 * len(X) * 8)

    distance_params = {"window": 0.1}
    expected = 0
    for i in range(len(X)):
        train_idx = [j for j in range(len(X)) if j != i]
        X_train = [X[j] for j in train_idx] if unequal else X[train_idx]
        knn = KNeighborsTimeSeriesClassifier(
            distance="dtw", distance_params=distance_params
        )
        knn.fit(X_train, y[train_idx])
        expected += int(knn.predict(X[i : i + 1])[0] == y[i])

    for n_jobs in (1, 2):
        assert ee_mod._loo_1nn_correct(X, y, "dtw", distance_params, n_jobs) == expected


def test_elastic_ensemble_single_class_cv():
    """A class with one case leaves a single class in a CV fold and raises."""
    X = np.random.RandomState(0).random_sample((10, 1, 10))
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    ee = ElasticEnsemble(distance_measures=["dtw"], proportion_of_param_options=0.05)
    with pytest.raises(ValueError, match="only one class being present in CV"):
        ee.fit(X, y)
