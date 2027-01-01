"""Tests for the R-Clustering clusterer."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from aeon.clustering.feature_based import RClusterer
from aeon.clustering.feature_based._r_clusterer import _PermutedMiniRocket
from aeon.datasets import load_arrow_head
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.transformations.collection.convolution_based import MiniRocket
from aeon.transformations.collection.convolution_based._minirocket import _quantiles


@pytest.mark.parametrize("n_channels", [1, 3])
def test_r_clusterer_separates_frequencies(n_channels):
    """Test series with different frequencies are clustered with unseen cases."""
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], 20)
    t = np.linspace(0, 2 * np.pi, 64)
    phase = rng.uniform(0, 2 * np.pi, (40, n_channels, 1))
    X = np.sin(np.where(y == 0, 2, 9)[:, None, None] * t + phase)
    X += rng.normal(scale=0.1, size=X.shape)

    clst = RClusterer(n_clusters=2, random_state=0).fit(X[::2])
    assert adjusted_rand_score(y[::2], clst.labels_) == 1
    assert adjusted_rand_score(y[1::2], clst.predict(X[1::2])) == 1


def test_r_clusterer_fit_predict_consistency():
    """Test predict on the training data gives the labels found in fit."""
    X, y = load_arrow_head()
    clst = RClusterer(n_clusters=3, random_state=0).fit(X)
    np.testing.assert_array_equal(clst.labels_, clst.predict(X))
    assert clst.cluster_centers_.shape == (3, clst.n_components_)
    # The paper reports an average of 0.32.
    assert adjusted_rand_score(y, clst.labels_) > 0.25


def test_r_clusterer_n_components():
    """Test the number of components follows the explained variance threshold."""
    X = make_example_3d_numpy(
        n_cases=12, n_timepoints=30, random_state=0, return_y=False
    )
    params = {"n_clusters": 2, "n_kernels": 84, "random_state": 0}

    clst = RClusterer(**params).fit(X)
    ratio = clst._pca.explained_variance_ratio_
    assert ratio[clst.n_components_ - 1] >= 0.01
    assert (ratio[clst.n_components_ :] < 0.01).all()

    # All the components are kept if none of them is below the threshold.
    clst = RClusterer(min_explained_variance=0, **params).fit(X)
    assert clst.n_components_ == 12
    # At least one component is kept.
    clst = RClusterer(min_explained_variance=1, **params).fit(X)
    assert clst.n_components_ == 1


@pytest.mark.parametrize("min_explained_variance", [-0.1, 1.1])
def test_r_clusterer_invalid_min_explained_variance(min_explained_variance):
    """Test invalid thresholds raise an error."""
    X = make_example_3d_numpy(n_cases=5, n_timepoints=20, return_y=False)
    clst = RClusterer(n_clusters=2, min_explained_variance=min_explained_variance)
    with pytest.raises(ValueError, match="min_explained_variance"):
        clst.fit(X)


def test_permuted_minirocket_biases():
    """Test the biases are quantiles of the series in a permuted order."""
    # With a single case the biases depend only on the quantiles and the kernels.
    X = make_example_3d_numpy(
        n_cases=1, n_timepoints=50, random_state=0, return_y=False
    )
    default = MiniRocket(n_kernels=84, random_state=0).fit(X)
    permuted = _PermutedMiniRocket(n_kernels=84, random_state=0).fit(X)

    X_ = X[0, 0].astype(np.float32)
    levels = []
    for trf in (default, permuted):
        ranks = []
        for kernel, bias in zip(MiniRocket._indices, trf.parameters[-1]):
            weights = np.full(9, -1, dtype=np.float32)
            weights[kernel] = 2
            conv = np.correlate(np.pad(X_, 4), weights, mode="valid")
            ranks.append(np.mean(conv < bias))
        levels.append(np.array(ranks))

    expected = _quantiles(84)
    np.testing.assert_allclose(levels[0], expected, atol=0.03)
    assert np.abs(levels[1] - expected).max() > 0.5
    np.testing.assert_allclose(np.sort(levels[1]), np.sort(expected), atol=0.03)
