"""Test MUSE multivariate classifier."""

import numpy as np
import pytest

from aeon.classification.dictionary_based import MUSE
from aeon.datasets import load_basic_motions
from aeon.testing.data_generation import make_example_3d_numpy


def test_muse():
    """Test MUSE with first order differences and incorrect input."""
    muse = MUSE(use_first_order_differences=True)
    X, y = make_example_3d_numpy(n_cases=10, n_channels=3, n_timepoints=5)
    X2 = muse._add_first_order_differences(X)
    assert X2.shape[2] == X.shape[2] and X2.shape[1] == X.shape[1] * 2
    with pytest.raises(ValueError, match="Error in MUSE, min_window"):
        muse.fit(X, y)


def test_muse_score():
    """Check MUSE's held-out accuracy on BasicMotions."""
    # load basic motions data
    X_train, y_train = load_basic_motions(split="train")
    X_test, y_test = load_basic_motions(split="test")

    # train muse
    muse = MUSE(window_inc=8, random_state=0)
    muse.fit(X_train, y_train)
    score = muse.score(X_test, y_test)

    assert isinstance(score, float)
    np.testing.assert_almost_equal(score, 1.0, decimal=4)


def test_muse_random_feature_selection_uses_random_state():
    """Test random feature selection gives the same fit for the same random_state."""
    X_train, y_train = load_basic_motions(split="train")
    X_test, _ = load_basic_motions(split="test")

    probas = []
    for global_seed in [1, 2]:
        np.random.seed(global_seed)
        muse = MUSE(
            window_inc=8,
            feature_selection="random",
            support_probabilities=True,
            random_state=0,
        )
        muse.fit(X_train, y_train)
        probas.append(muse.predict_proba(X_test))

    np.testing.assert_array_equal(probas[0], probas[1])
    seeds = [sfa.random_state for channel in muse.SFA_transformers for sfa in channel]
    assert len(set(seeds)) == len(seeds)

    muse = MUSE(window_inc=8, feature_selection="random").fit(X_train, y_train)
    assert all(sfa.random_state is None for ch in muse.SFA_transformers for sfa in ch)
