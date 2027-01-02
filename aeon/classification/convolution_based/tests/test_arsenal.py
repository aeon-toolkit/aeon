"""Arsenal test code."""

import re

import numpy as np
import pytest
from sklearn.linear_model import RidgeClassifierCV

from aeon.classification.convolution_based import Arsenal
from aeon.classification.convolution_based._arsenal import (
    _aggregate_class_votes,
    _fit_ridge_classifier,
    _get_oob_indices,
    _normalise_oob_probabilities,
)
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.transformations.collection import Normalizer
from aeon.transformations.collection.convolution_based import (
    MiniRocket,
    MultiRocket,
    Rocket,
)


def test_contracted_arsenal():
    """Contracted Arsenal builds at least two members and respects the cap."""
    X_train, y_train = make_example_3d_numpy()

    contract_max_n_estimators = 3
    arsenal = Arsenal(
        time_limit_in_minutes=0.25,
        contract_max_n_estimators=contract_max_n_estimators,
        n_kernels=20,
    )
    arsenal.fit(X_train, y_train)
    assert 1 < len(arsenal.estimators_) <= contract_max_n_estimators


@pytest.mark.parametrize("n_channels", [1, 4])
@pytest.mark.parametrize(
    ("rocket_transform", "expected_transformer"),
    [
        ("rocket", Rocket),
        ("minirocket", MiniRocket),
        ("multirocket", MultiRocket),
    ],
)
def test_arsenal_rocket_variants(rocket_transform, expected_transformer, n_channels):
    """Every ensemble member is built on the requested rocket transformer."""
    n_estimators = 2
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=n_channels, n_timepoints=50, random_state=0
    )

    clf = Arsenal(
        n_kernels=100,
        rocket_transform=rocket_transform,
        max_dilations_per_kernel=2,
        n_estimators=n_estimators,
        random_state=0,
    )
    clf.fit(X, y)

    assert len(clf.estimators_) == n_estimators
    for pipeline in clf.estimators_:
        assert isinstance(pipeline[0], expected_transformer)


def test_arsenal_invalid_rocket_transform():
    """An unknown rocket_transform raises at fit."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=20, random_state=0)

    with pytest.raises(ValueError, match="Invalid Rocket transformer"):
        Arsenal(rocket_transform="fubar").fit(X, y)


def test_arsenal_normalises_rocket_input_once(monkeypatch):
    """Input is normalised once per fit and once per predict, not per member."""
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=3, n_timepoints=30, random_state=0
    )
    original_fit_transform = Normalizer.fit_transform
    call_count = 0

    def counting_fit_transform(self, X, y=None):
        nonlocal call_count
        call_count += 1
        return original_fit_transform(self, X, y)

    monkeypatch.setattr(Normalizer, "fit_transform", counting_fit_transform)

    arsenal = Arsenal(
        n_kernels=20,
        n_estimators=3,
        random_state=0,
    ).fit(X, y)
    arsenal.predict_proba(X)

    assert call_count == 2


def test_arsenal_rocket_pipeline_accepts_raw_input():
    """Stored pipelines predict on raw input as Arsenal does on normalised input."""
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=3, n_timepoints=30, random_state=0
    )
    arsenal = Arsenal(
        n_kernels=20,
        n_estimators=2,
        random_state=0,
    ).fit(X, y)
    pipeline = arsenal.estimators_[0]
    rocket, scaler, ridge = (step[1] for step in pipeline.steps)

    expected = pipeline.predict(X)
    X_normalised = Normalizer().fit_transform(X)
    transformed = rocket._transform_kernels(X_normalised)
    actual = ridge.predict(scaler.transform(transformed))

    np.testing.assert_array_equal(actual, expected)


def test_arsenal_oob_indices_with_duplicates():
    """OOB indices are the sorted cases absent from a duplicated bootstrap."""
    subsample = np.array([4, 0, 4, 2, 0, 6, 2])

    oob = _get_oob_indices(subsample, n_cases=7)

    np.testing.assert_array_equal(oob, [1, 3, 5])


def test_arsenal_oob_probability_normalisation():
    """OOB rows divide by their available weight; unseen rows become uniform."""
    probabilities = np.array(
        [
            [0.5, 0.0],
            [0.0, 0.25],
            [0.5, 0.25],
            [0.0, 0.0],
        ]
    )
    weights = [0.5, 0.25]
    oobs = [np.array([0, 2]), np.array([1, 2])]

    actual = _normalise_oob_probabilities(
        probabilities,
        weights,
        oobs,
        n_classes=2,
    )

    expected = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [2 / 3, 1 / 3],
            [0.5, 0.5],
        ]
    )
    np.testing.assert_allclose(actual, expected)


def test_arsenal_class_vote_aggregation():
    """Weighted class-index votes aggregate into the expected probabilities."""
    predictions = [
        np.array([0, 1, 1]),
        np.array([1, 1, 0]),
    ]
    weights = [0.75, 0.25]

    probabilities = _aggregate_class_votes(
        predictions,
        weights,
        n_cases=3,
        n_classes=2,
    )

    expected = np.array(
        [
            [0.75, 0.25],
            [0.0, 1.0],
            [0.25, 0.75],
        ]
    )
    np.testing.assert_array_equal(probabilities, expected)


def test_arsenal_fit_predict_returns_train_estimates():
    """Arsenal fit_predict labels come from valid OOB probability estimates."""
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=1, n_timepoints=20, random_state=0
    )

    clf = Arsenal(n_kernels=5, n_estimators=2, random_state=0)
    proba = clf.fit_predict_proba(X, y)

    assert proba.shape == (len(y), clf.n_classes_)
    assert np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(y)))

    predictions = Arsenal(n_kernels=5, n_estimators=2, random_state=0).fit_predict(X, y)
    assert predictions.shape == (len(y),)
    assert set(predictions).issubset(set(clf.classes_))


def test_arsenal_class_weight_reaches_ridge():
    """The class_weight parameter is passed to every member's ridge."""
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=1, n_timepoints=30, random_state=0
    )

    clf = Arsenal(
        n_kernels=20, n_estimators=2, class_weight="balanced", random_state=0
    ).fit(X, y)

    for pipeline in clf.estimators_:
        assert pipeline[-1].class_weight == "balanced"


def test_arsenal_weights_are_cv_accuracies():
    """Ensemble weights are LOO CV accuracies, so they lie in [0, 1]."""
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=1, n_timepoints=30, random_state=0
    )

    clf = Arsenal(n_kernels=20, n_estimators=3, random_state=0).fit(X, y)

    assert len(clf.weights_) == 3
    assert all(0 <= weight <= 1 for weight in clf.weights_)


def test_arsenal_binary_weights_are_not_degenerate():
    """Binary member weights are real accuracies, not the constant 1.0 from sklearn."""
    X, y = make_example_3d_numpy(
        n_cases=40, n_channels=1, n_timepoints=30, random_state=0
    )

    clf = Arsenal(n_kernels=20, n_estimators=5, random_state=0).fit(X, y)

    assert len(set(clf.weights_)) > 1
    assert all(0 < weight <= 1 for weight in clf.weights_)


@pytest.mark.parametrize("rocket_transform", ["rocket", "minirocket"])
def test_arsenal_zero_weight_sum_uses_equal_weights(rocket_transform):
    """All-zero member weights fall back to equal weights, not NaN."""
    # constant series give constant features, so with balanced classes each LOO
    # prediction falls to the other class and every member weight is 0
    X = np.zeros((10, 1, 20))
    y = np.array([0] * 5 + [1] * 5)

    clf = Arsenal(
        n_kernels=20,
        n_estimators=2,
        rocket_transform=rocket_transform,
        random_state=0,
    )
    clf.fit(X, y)
    assert clf.weights_ == [1.0, 1.0]

    probas = clf.predict_proba(X)
    assert np.isfinite(probas).all()
    np.testing.assert_allclose(probas.sum(axis=1), 1.0)
    assert np.isin(clf.predict(X), [0, 1]).all()


@pytest.mark.multithreading
def test_arsenal_n_jobs_does_not_change_output():
    """Threaded and sequential Arsenal fits produce identical results."""
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=1, n_timepoints=30, random_state=0
    )
    X_test, _ = make_example_3d_numpy(
        n_cases=10, n_channels=1, n_timepoints=30, random_state=1
    )

    sequential = Arsenal(n_kernels=20, n_estimators=3, random_state=0, n_jobs=1)
    threaded = Arsenal(n_kernels=20, n_estimators=3, random_state=0, n_jobs=2)

    sequential.fit(X, y)
    threaded.fit(X, y)
    assert threaded._n_jobs == 2

    np.testing.assert_array_equal(sequential.weights_, threaded.weights_)
    np.testing.assert_array_equal(
        sequential.predict_proba(X_test), threaded.predict_proba(X_test)
    )

    sequential_train = Arsenal(
        n_kernels=20, n_estimators=3, random_state=0, n_jobs=1
    ).fit_predict_proba(X, y)
    threaded_train = Arsenal(
        n_kernels=20, n_estimators=3, random_state=0, n_jobs=2
    ).fit_predict_proba(X, y)
    np.testing.assert_array_equal(sequential_train, threaded_train)


@pytest.mark.parametrize("verbose", [0, 1, 2])
def test_arsenal_verbosity_levels(verbose, capsys):
    """Arsenal verbosity controls summary and per-estimator progress."""
    X, y = make_example_3d_numpy(
        n_cases=20,
        n_timepoints=24,
        n_labels=2,
        random_state=0,
    )
    arsenal = Arsenal(
        n_kernels=20,
        n_estimators=2,
        random_state=0,
        verbose=verbose,
    )

    arsenal.fit(X, y)
    output = capsys.readouterr().out

    if verbose == 0:
        assert output == ""
    else:
        assert "[Arsenal] Starting fit:" in output
        assert "[Arsenal] Finished fit: built=2" in output
        if verbose == 1:
            assert "[Arsenal] Progress: built=" in output
            assert "[Arsenal] Estimator " not in output
        else:
            assert "[Arsenal] Estimator 1/2:" in output
            assert "estimated_remaining=" in output


@pytest.mark.parametrize(
    ("time_limit_in_minutes", "remaining_time_pattern"),
    [
        (1, r"contract_remaining=\d+(?:\.\d+)?s"),
        (2, r"contract_remaining=\d+m \d+s"),
        (120, r"contract_remaining=\d+h \d+m"),
    ],
)
def test_arsenal_contract_verbosity_reports_remaining_time(
    time_limit_in_minutes, remaining_time_pattern, capsys
):
    """Arsenal level-two output formats the remaining fit contract."""
    X, y = make_example_3d_numpy(
        n_cases=20,
        n_timepoints=24,
        n_labels=2,
        random_state=0,
    )
    arsenal = Arsenal(
        n_kernels=20,
        time_limit_in_minutes=time_limit_in_minutes,
        contract_max_n_estimators=1,
        random_state=0,
        verbose=2,
    )

    arsenal.fit(X, y)
    output = capsys.readouterr().out

    assert "[Arsenal] Estimator 1:" in output
    assert re.search(remaining_time_pattern, output)
    assert "estimated_remaining=" not in output


@pytest.mark.parametrize(
    ("time_limit_in_minutes", "reports_progress"),
    [(1e-06, True), (120, False)],
)
def test_arsenal_contract_level_one_progress_is_rate_limited(
    time_limit_in_minutes, reports_progress, capsys
):
    """Level-one contract progress is emitted per tenth of the contract.

    A contract far shorter than the fit reports progress, a contract far
    longer than the fit is silent, and per-estimator lines never appear at
    level one.
    """
    X, y = make_example_3d_numpy(
        n_cases=20,
        n_timepoints=24,
        n_labels=2,
        random_state=0,
    )
    arsenal = Arsenal(
        n_kernels=20,
        time_limit_in_minutes=time_limit_in_minutes,
        contract_max_n_estimators=1,
        random_state=0,
        verbose=1,
    )

    arsenal.fit(X, y)
    output = capsys.readouterr().out

    assert ("[Arsenal] Progress: built=" in output) is reports_progress
    assert "[Arsenal] Estimator " not in output


@pytest.mark.multithreading
def test_parallel_verbose_fit_preserves_predictions(capsys):
    """Verbose batching preserves deterministic parallel Arsenal output."""
    X, y = make_example_3d_numpy(
        n_cases=20,
        n_timepoints=24,
        n_labels=2,
        random_state=0,
    )
    quiet = Arsenal(
        n_kernels=20,
        n_estimators=4,
        n_jobs=2,
        random_state=0,
    ).fit(X, y)
    verbose = Arsenal(
        n_kernels=20,
        n_estimators=4,
        n_jobs=2,
        random_state=0,
        verbose=2,
    ).fit(X, y)

    np.testing.assert_allclose(verbose.predict_proba(X), quiet.predict_proba(X))
    assert verbose._n_jobs == 2
    output = capsys.readouterr().out
    assert "[Arsenal] Estimator 1/4:" in output
    assert "[Arsenal] Estimator 4/4:" in output


def test_arsenal_one_training_case_per_class():
    """Members are weighted equally if every LOO CV accuracy is 0."""
    X, y = make_example_3d_numpy(n_cases=6, n_timepoints=30, n_labels=6, random_state=0)
    arsenal = Arsenal(n_kernels=50, n_estimators=3, random_state=0)
    arsenal.fit(X, y)

    assert arsenal.weights_ == [1.0, 1.0, 1.0]
    probas = arsenal.predict_proba(X)
    np.testing.assert_allclose(probas.sum(axis=1), 1.0)
    # the members' votes are used rather than discarded for uniform probabilities
    assert not np.allclose(probas, 1 / 6)
    np.testing.assert_array_equal(arsenal.predict(X), y)

    train_probas = arsenal.fit_predict_proba(X, y)
    np.testing.assert_allclose(train_probas.sum(axis=1), 1.0)


def _raise_on_loo_fit(monkeypatch):
    """Make the leave-one-out ridge fit raise as on SVD non-convergence."""
    original_fit = RidgeClassifierCV.fit

    def flaky_fit(self, X, y, sample_weight=None):
        if self.cv is None:
            raise np.linalg.LinAlgError("SVD did not converge")
        return original_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(RidgeClassifierCV, "fit", flaky_fit)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_fit_ridge_classifier_falls_back_on_svd_failure(monkeypatch, n_classes):
    """SVD non-convergence in LOO alpha selection retries with explicit CV (#3738)."""
    _raise_on_loo_fit(monkeypatch)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 20))
    y = np.arange(60) % n_classes

    ridge = _fit_ridge_classifier(X, y, class_weight=None)

    assert ridge.cv == 5
    assert 0 <= ridge.best_score_ <= 1
    assert np.isin(ridge.predict(X), np.unique(y)).all()


def test_fit_ridge_classifier_reraises_for_singleton_class(monkeypatch):
    """With no valid CV split the original LinAlgError propagates (#3738)."""
    _raise_on_loo_fit(monkeypatch)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(21, 20))
    y = np.array([0] * 20 + [1])

    with pytest.raises(np.linalg.LinAlgError, match="SVD did not converge"):
        _fit_ridge_classifier(X, y, class_weight=None)
