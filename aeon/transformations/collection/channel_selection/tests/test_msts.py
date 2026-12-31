"""Tests for the MSTS channel selector."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_mutual_info_score

from aeon.datasets import load_basic_motions
from aeon.transformations.collection.channel_selection import MSTS
from aeon.transformations.collection.channel_selection._msts import _merit_score


def test_msts_matches_reference_on_basic_motions():
    """Match the authors' five-fold DTW search on subsampled BasicMotions."""
    X, y = load_basic_motions(split="train")
    # Keep every fifth time point to limit DTW cost when Numba is disabled.
    selector = MSTS(n_splits=5).fit(X[:, :, ::5], y)

    # Reference results from https://github.com/bahavathyk/MSTS/tree/70092a3
    subsets, scores = zip(*selector.selection_history_)
    assert subsets == ((0, 5), (0, 2, 5), (0, 1, 2, 5), (0, 1, 2, 4, 5))
    np.testing.assert_allclose(
        scores, [0.9172988998, 0.9223761893, 0.9239173238, 0.9258032226]
    )


def test_msts_merit_score_matches_definition():
    """The merit score uses mean class agreement and pair agreement."""
    class_scores = np.array([0.8, 0.6, 0.2])
    pair_scores = np.array([[1, 0.5, 0.1], [0.5, 1, 0.3], [0.1, 0.3, 1]])

    assert _merit_score(class_scores, pair_scores, (0, 1)) == pytest.approx(
        1.4 / np.sqrt(2 + 2 * 0.5)
    )
    assert _merit_score(class_scores, pair_scores, (0, 1, 2)) == pytest.approx(
        1.6 / np.sqrt(3 + 6 * 0.3)
    )


def test_msts_negative_redundancy():
    """Below-chance agreement gives the same merit as zero redundancy."""
    class_scores = np.array([0.1, 0.1])
    pair_scores = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert _merit_score(class_scores, pair_scores, (0, 1)) == pytest.approx(
        class_scores.sum() / np.sqrt(2)
    )


def test_msts_adds_complementary_channels_and_stops_before_duplicate():
    """Each bit of the class label is useful once, even when repeated."""
    y = np.tile(np.arange(8), 4)
    # Channels 0 and 1 encode the same bit, channels 2 and 3 encode the others.
    bits = y[:, None] & [1, 1, 2, 4]
    X = bits[:, :, None] + np.arange(3)
    selector = MSTS(n_splits=2)
    Xt = selector.fit_transform(X, y)

    expected = [0, 2, 3]
    assert selector.channels_selected_ == expected
    subsets, scores = zip(*selector.selection_history_)
    assert subsets == ((0, 2), tuple(expected))
    assert np.all(np.diff(scores) > 0)
    assert selector.selected_merit_score_ == scores[-1]
    np.testing.assert_array_equal(Xt, X[:, expected])


@pytest.mark.parametrize("n_channels", [1, 2])
def test_msts_retains_single_channel_or_initial_pair(n_channels):
    """Even a perfect first channel does not displace the initial pair."""
    y = np.array(["a", "b", "a", "b"])
    levels = np.array([[0, 10, 0, 10], [0, 10, 1, 2]])
    X = levels[:n_channels].T[:, :, None] + np.arange(3)
    selector = MSTS(n_splits=2).fit(X, y)

    assert selector.channels_selected_ == list(range(n_channels))
    np.testing.assert_array_equal(selector.channel_predictions_[:, 0], y)
    if n_channels == 1:
        assert selector.selected_merit_score_ == pytest.approx(1.0)
    else:
        # The final case is closer to the first training case than the second.
        np.testing.assert_array_equal(
            selector.channel_predictions_[:, 1], y[[0, 1, 2, 0]]
        )
        assert selector.selected_merit_score_ < selector.channel_class_scores_[0]


def test_msts_agreement_scores_match_predictions():
    """Class and pair scores store the raw AMI of the out-of-fold predictions."""
    y = np.array(["a", "b"] * 6)
    X = np.random.default_rng(1).normal(size=(len(y), 4, 8))
    selector = MSTS(n_splits=2, random_state=0).fit(X, y)
    predictions = selector.channel_predictions_.T
    np.testing.assert_allclose(
        selector.channel_class_scores_,
        [adjusted_mutual_info_score(y, p) for p in predictions],
    )
    np.testing.assert_allclose(
        selector.channel_pair_scores_,
        [[adjusted_mutual_info_score(p, q) for q in predictions] for p in predictions],
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_splits": 1}, "n_splits"),
        ({"n_jobs": 1.5}, "n_jobs"),
    ],
)
def test_msts_validates_parameters(kwargs, message):
    """MSTS rejects invalid cross-validation and threading parameters."""
    y = np.array([0, 1] * 3)
    X = np.arange(len(y) * 4).reshape(len(y), 1, -1)
    with pytest.raises(ValueError, match=message):
        MSTS(**kwargs).fit(X, y)


def test_msts_requires_enough_cases_per_class():
    """MSTS requires every class to appear in each validation-fold scheme."""
    X = np.zeros((5, 2, 8))
    y = np.array([0, 0, 0, 1, 1])

    with pytest.raises(ValueError, match="Each class must contain"):
        MSTS(n_splits=3).fit(X, y)
