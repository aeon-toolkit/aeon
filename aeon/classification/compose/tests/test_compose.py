"""Tests for classification compose estimators."""

import numpy as np
import pytest

from aeon.classification import DummyClassifier
from aeon.classification.compose import ClassifierChannelEnsemble
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.testing.data_generation import make_example_3d_numpy_list


def test_classifier_channel_ensemble_with_remainder():
    """Test ClassifierChannelEnsemble fits remaining channels with remainder."""
    X = np.random.RandomState(0).rand(10, 3, 5)
    y = np.array([0, 1] * 5)

    clf = ClassifierChannelEnsemble(
        classifiers=[("first", DummyClassifier())],
        channels=[0],
        remainder=DummyClassifier(),
    )

    clf.fit(X, y)

    assert len(clf.ensemble_) == 2
    assert clf.ensemble_[1][0] == "Remainder"
    assert clf.channels_[1] == [1, 2]

    preds = clf.predict(X)
    assert preds.shape == (10,)


@pytest.mark.parametrize("majority_vote", [True, False])
def test_classifier_channel_ensemble_unequal_length(majority_vote):
    """Test ClassifierChannelEnsemble predictions for unequal length series."""
    X, y = make_example_3d_numpy_list(n_cases=10, n_channels=2, random_state=0)

    clf = ClassifierChannelEnsemble(
        classifiers=[
            ("knn1", KNeighborsTimeSeriesClassifier()),
            ("knn2", KNeighborsTimeSeriesClassifier()),
        ],
        channels=[0, 1],
        majority_vote=majority_vote,
    )
    clf.fit(X, y)

    # each 1-NN classifier returns the training labels, so the ensemble must too
    np.testing.assert_array_equal(clf.predict(X), y)
