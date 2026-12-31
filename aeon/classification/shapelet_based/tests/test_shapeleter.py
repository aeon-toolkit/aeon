"""Tests for Shapeleter classifier."""

import numpy as np
import pytest

from aeon.classification.shapelet_based._shapeleter import ShapeleterClassifier
from aeon.datasets import load_unit_test

_N_CASES = 8
_N_CLASSES = 2
_N_TIMEPOINTS = 30


def _make_classification_data(
    n_cases=_N_CASES,
    n_classes=_N_CLASSES,
    n_timepoints=_N_TIMEPOINTS,
    seed=42,
):
    """Create synthetic univariate series and cyclic class labels."""
    X = np.random.RandomState(seed).normal(size=(n_cases, 1, n_timepoints))
    y = np.arange(n_cases) % n_classes
    return X, y


def test_shapeleter_classifier_4views_and_voters():
    """Test 4 representation transformers and 4 distinct ensemble voters fit."""
    X, y = _make_classification_data()
    clf = ShapeleterClassifier(
        max_shapelets=10,
        per_shapelets=5,
        max_iter=2,
        random_state=42,
    )
    clf.fit(X, y)
    preds = clf.predict(X)

    assert len(preds) == _N_CASES
    assert hasattr(clf, "classes_")
    assert hasattr(clf, "transformer_raw_")
    assert hasattr(clf, "transformer_t0_")
    assert hasattr(clf, "transformer_t1_")
    assert hasattr(clf, "transformer_t2_")
    voters = [clf.clf_v0_, clf.clf_v1_, clf.clf_v2_, clf.clf_v3_]
    assert len({id(v) for v in voters}) == 4
    assert np.all(np.isin(preds, clf.classes_))


def test_shapeleter_classifier_predict_proba_vote_shares():
    """Test that predict_proba returns vote shares that strictly agree with predict."""
    X, y = _make_classification_data()
    clf = ShapeleterClassifier(
        max_shapelets=10,
        per_shapelets=5,
        max_iter=2,
        random_state=42,
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    probas = clf.predict_proba(X)

    assert probas.shape == (_N_CASES, _N_CLASSES)
    assert np.all(probas >= 0.0)
    assert np.all(probas <= 1.0)
    np.testing.assert_allclose(np.sum(probas, axis=1), 1.0, atol=1e-5)

    # In 4-voter hard voting, probabilities are multiples of 0.25
    valid_shares = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    for val in probas.ravel():
        assert np.any(np.isclose(val, valid_shares, atol=1e-5))

    # Predicted class must match argmax of probas (ties resolved to lower class index)
    predicted_indices = np.array([list(clf.classes_).index(p) for p in preds])
    np.testing.assert_array_equal(np.argmax(probas, axis=1), predicted_indices)


def test_shapeleter_classifier_unit_test():
    """Test ShapeleterClassifier on UnitTest dataset to verify stability."""
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")

    clf = ShapeleterClassifier(
        max_shapelets=50,
        per_shapelets=10,
        max_iter=5,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probas = clf.predict_proba(X_test)

    assert preds.shape == (len(X_test),)
    assert probas.shape == (len(X_test), len(clf.classes_))
    predicted_indices = np.array([list(clf.classes_).index(p) for p in preds])
    np.testing.assert_array_equal(np.argmax(probas, axis=1), predicted_indices)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shapeleter_classifier_unit_test_fits(seed):
    """Regression: UnitTest fits and predicts without constant feature pair crashes."""
    X, y = load_unit_test(split="train")
    clf = ShapeleterClassifier(
        max_shapelets=50, per_shapelets=10, max_iter=2, random_state=seed
    )
    clf.fit(X, y)
    proba = clf.predict_proba(X)
    assert np.all(np.isfinite(proba))


def _fitted_clf():
    X, y = _make_classification_data()
    clf = ShapeleterClassifier(
        max_shapelets=10, per_shapelets=5, max_iter=2, random_state=42
    )
    clf.fit(X, y)
    return clf, X


def test_shapeleter_classifier_view_widths():
    """V0 = 4 reps x (min + soo); V1..V3 = V0 + one more positional block."""
    clf, X = _fitted_clf()
    v0, v1, v2, v3 = clf._assemble_views(X)
    n_shp = sum(
        len(t.shapelet_lengths_)
        for t in (
            clf.transformer_raw_,
            clf.transformer_t0_,
            clf.transformer_t1_,
            clf.transformer_t2_,
        )
    )
    assert v0.shape == (_N_CASES, 2 * n_shp)
    for v in (v1, v2, v3):
        assert v.shape == (_N_CASES, 4 * n_shp)


class _StubVoter:
    def __init__(self, label):
        self.label = label

    def predict(self, v):
        return np.full(len(v), self.label)


@pytest.mark.parametrize("votes", [(0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 0, 0)])
def test_shapeleter_classifier_tie_goes_to_first_class(votes, monkeypatch):
    """2-2 tie must resolve to the first (sorted) class, like np.argmax."""
    clf, X = _fitted_clf()
    dummy = np.zeros((len(X), 1))
    monkeypatch.setattr(clf, "_assemble_views", lambda X: (dummy,) * 4)
    for name, lab in zip(("clf_v0_", "clf_v1_", "clf_v2_", "clf_v3_"), votes):
        setattr(clf, name, _StubVoter(lab))
    assert np.all(clf._predict(X) == clf.classes_[0])
    np.testing.assert_allclose(clf._predict_proba(X), 0.5)


def test_shapeleter_classifier_multiclass():
    """Verify multiclass classification with probability normalization."""
    n_cases = 12
    n_classes = 3
    X, y = _make_classification_data(n_cases=n_cases, n_classes=n_classes, seed=0)
    clf = ShapeleterClassifier(
        max_shapelets=20, per_shapelets=5, max_iter=2, random_state=42
    )
    clf.fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (n_cases, n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(clf.predict(X)) <= set(range(n_classes))
