"""Tests for time series kernel kmeans."""

import pickle

import numpy as np
import pytest
from sklearn.cluster import KMeans

from aeon.clustering._kernel_k_means import (
    TimeSeriesKernelKMeans,
    _compute_inertia,
    _compute_kernel_distances,
    _gak,
    _kdtw,
    _unnormalized_gak,
)
from aeon.datasets import load_basic_motions

max_train = 5

X_train, y_train = load_basic_motions(split="train")
X_test, y_test = load_basic_motions(split="test")


def _reference_gak(x, y, sigma):
    """Compute the unnormalized GAK with a direct-space dynamic program."""
    squared_distances = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)
    local_kernel = np.exp(-squared_distances / (2 * sigma**2))
    local_kernel /= 2 - local_kernel

    cumulative = np.zeros((len(x) + 1, len(y) + 1))
    cumulative[0, 0] = 1.0
    for i in range(len(x)):
        for j in range(len(y)):
            cumulative[i + 1, j + 1] = local_kernel[i, j] * (
                cumulative[i, j] + cumulative[i, j + 1] + cumulative[i + 1, j]
            )
    return cumulative[-1, -1]


def _separated_univariate_data(dtype=np.float64, offset=0.0):
    return (
        np.array(
            [
                [[0.0, 0.0]],
                [[0.0, 1.0]],
                [[1.0, 0.0]],
                [[4.0, 4.0]],
                [[4.0, 5.0]],
                [[5.0, 4.0]],
            ],
            dtype=dtype,
        )
        + offset
    )


def test_kernel_k_means_gak():
    """Test implementation of kernel k means with GAK kernel."""
    kernel_kmeans = TimeSeriesKernelKMeans(random_state=1, n_clusters=3)
    kernel_kmeans.fit(X_train[0:max_train])
    predictions = kernel_kmeans.predict(X_test[0:max_train])
    proba = kernel_kmeans.predict_proba(X_test[0:max_train])

    assert np.unique(kernel_kmeans.labels_).size == 3
    assert np.array_equal(
        kernel_kmeans.predict(X_train[0:max_train]), kernel_kmeans.labels_
    )
    assert np.all((0 <= predictions) & (predictions < 3))
    assert 1 <= kernel_kmeans.n_iter_ <= kernel_kmeans.max_iter
    assert proba.shape == (max_train, 3)

    for val in proba:
        assert np.count_nonzero(val == 1.0) == 1


def test_kernel_k_means_gak_auto_sigma():
    """GAK supports deterministic automatic bandwidth selection."""
    kernel_kmeans = TimeSeriesKernelKMeans(
        random_state=1,
        n_clusters=3,
        kernel_params={"sigma": "auto"},
    )
    kernel_kmeans.fit(X_train[:max_train])
    first_labels = kernel_kmeans.labels_.copy()
    first_sigma = kernel_kmeans.sigma_gak_
    first_inertia = kernel_kmeans.inertia_

    kernel_kmeans.fit(X_train[:max_train])

    assert kernel_kmeans.sigma_gak_ == first_sigma
    assert kernel_kmeans.inertia_ == pytest.approx(first_inertia)
    np.testing.assert_array_equal(kernel_kmeans.labels_, first_labels)
    assert np.unique(kernel_kmeans.labels_).size == 3


def test_kernel_k_means_kdtw():
    """Test implementation of kernel k means with KDTW kernel."""
    kernel_kmeans_kdtw = TimeSeriesKernelKMeans(
        kernel="kdtw",
        random_state=1,
        n_clusters=3,
        kernel_params={"sigma": 2.0, "epsilon": 1e-4},
    )
    kernel_kmeans_kdtw.fit(X_train[0:max_train])
    kdtw_results = kernel_kmeans_kdtw.predict(X_test[0:max_train])
    kdtw_proba = kernel_kmeans_kdtw.predict_proba(X_test[0:max_train])

    assert np.unique(kernel_kmeans_kdtw.labels_).size == 3
    assert np.array_equal(
        kernel_kmeans_kdtw.predict(X_train[0:max_train]),
        kernel_kmeans_kdtw.labels_,
    )
    assert np.all((0 <= kdtw_results) & (kdtw_results < 3))
    assert 1 <= kernel_kmeans_kdtw.n_iter_ <= kernel_kmeans_kdtw.max_iter
    assert kdtw_proba.shape == (max_train, 3)

    for val in kdtw_proba:
        assert np.count_nonzero(val == 1.0) == 1


def test_kernel_k_means_kdtw_default_parameters():
    """Default KDTW parameters should not collapse all training cases."""
    kernel_kmeans = TimeSeriesKernelKMeans(
        kernel="kdtw",
        random_state=1,
        n_clusters=3,
    )
    kernel_kmeans.fit(X_train[:max_train])

    assert np.unique(kernel_kmeans.labels_).size == 3
    assert kernel_kmeans.n_iter_ > 0


def test_kernel_k_means_kdtw_does_not_mutate_kernel():
    """KDTW fit must not overwrite the ``kernel`` parameter.

    Regression test for issue #3422: the resolved callable should be stored
    in the fitted ``kernel_`` attribute, leaving the ``kernel`` parameter (and
    therefore ``get_params``) unchanged so that repeated fits behave the same.
    """
    kernel_kmeans_kdtw = TimeSeriesKernelKMeans(
        kernel="kdtw",
        random_state=1,
        n_clusters=3,
        kernel_params={"sigma": 2.0, "epsilon": 1e-4},
    )

    kernel_kmeans_kdtw.fit(X_train[0:max_train])

    assert kernel_kmeans_kdtw.kernel == "kdtw"
    assert kernel_kmeans_kdtw.get_params()["kernel"] == "kdtw"
    assert callable(kernel_kmeans_kdtw.kernel_)
    assert np.unique(kernel_kmeans_kdtw.labels_).size == kernel_kmeans_kdtw.n_clusters

    # a second fit must still take the KDTW code path and yield the same labels
    first_labels = kernel_kmeans_kdtw.labels_.copy()
    kernel_kmeans_kdtw.fit(X_train[0:max_train])
    assert np.array_equal(kernel_kmeans_kdtw.labels_, first_labels)


@pytest.mark.parametrize(
    "kernel,kernel_params",
    [("gak", {"sigma": 5.0}), ("kdtw", {"sigma": 5.0})],
)
def test_kernel_k_means_recovers_separated_groups(kernel, kernel_params):
    """GAK and KDTW separate clearly distinct groups."""
    X = _separated_univariate_data()
    expected = np.array([0, 0, 0, 1, 1, 1])
    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel=kernel,
        kernel_params=kernel_params,
        n_init=5,
        random_state=7,
    ).fit(X)

    predicted = model.predict(X)
    np.testing.assert_array_equal(
        predicted[:, None] == predicted[None, :],
        expected[:, None] == expected[None, :],
    )


def test_kernel_k_means_empty_clusters():
    """Identical series force an empty cluster and leave the estimator unfitted."""
    X = np.zeros((4, 1, 3))
    kernel_kmeans = TimeSeriesKernelKMeans(n_clusters=2, kernel="rbf", random_state=1)

    with pytest.raises(ValueError, match="No valid clustering"):
        kernel_kmeans.fit(X)

    assert not kernel_kmeans.is_fitted


def test_kernel_k_means_uses_general_kernel_distance():
    """Kernel distances include both diagonal and within-cluster terms."""
    K = np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0], [4.0, 8.0, 16.0]])
    diagonal = np.diag(K)
    labels = np.array([0, 0, 1])

    distances, _, sizes, within_sums = _compute_kernel_distances(
        K, diagonal, labels, n_clusters=2
    )

    np.testing.assert_allclose(distances, [[0.25, 9.0], [0.25, 4.0], [6.25, 0.0]])
    np.testing.assert_array_equal(sizes, [2, 1])
    np.testing.assert_allclose(within_sums, [9.0, 16.0])


def test_linear_kernel_distances_match_euclidean_kmeans():
    """Linear kernel distances match squared distances to Euclidean centroids."""
    X = np.array(
        [[0.0, 0.0], [0.0, 2.0], [1.0, 1.0], [5.0, 0.0], [5.0, 2.0], [4.0, 1.0]]
    )
    initial_labels = np.array([0, 0, 0, 1, 1, 1])
    K = X @ X.T
    centroids = np.vstack(
        [X[initial_labels == cluster].mean(axis=0) for cluster in range(2)]
    )

    kernel_distances, _, _, _ = _compute_kernel_distances(
        K, np.diag(K), initial_labels, n_clusters=2
    )
    euclidean_distances = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)

    np.testing.assert_allclose(kernel_distances, euclidean_distances, rtol=1e-14)

    kmeans = KMeans(
        n_clusters=2,
        init=centroids,
        n_init=1,
        max_iter=1,
        tol=0.0,
        random_state=0,
    ).fit(X)
    kernel_labels = kernel_distances.argmin(axis=1)
    np.testing.assert_array_equal(
        kernel_labels[:, None] == kernel_labels[None, :],
        kmeans.labels_[:, None] == kmeans.labels_[None, :],
    )

    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel="linear",
        n_init=1,
        max_iter=20,
        tol=0.0,
        random_state=4,
    )
    initial_labels = model._initial_labels(len(X), np.random.RandomState(4))
    initial_centers = np.vstack(
        [X[initial_labels == cluster].mean(axis=0) for cluster in range(2)]
    )
    model.fit(X[:, None, :])
    actual_kmeans = KMeans(
        n_clusters=2,
        init=initial_centers,
        n_init=1,
        max_iter=20,
        tol=0.0,
        random_state=0,
    ).fit(X)
    assert not np.array_equal(
        model.labels_[:, None] == model.labels_[None, :],
        initial_labels[:, None] == initial_labels[None, :],
    )
    np.testing.assert_array_equal(
        model.labels_[:, None] == model.labels_[None, :],
        actual_kmeans.labels_[:, None] == actual_kmeans.labels_[None, :],
    )

    model_kernel = X @ X.T
    expected_inertia = 0.0
    for cluster in range(2):
        members = np.flatnonzero(model.labels_ == cluster)
        for i in members:
            expected_inertia += (
                model_kernel[i, i]
                - 2 * model_kernel[i, members].sum() / members.size
                + model_kernel[np.ix_(members, members)].sum() / members.size**2
            )
    assert model.inertia_ == pytest.approx(expected_inertia, rel=1e-14)
    np.testing.assert_array_equal(model.predict(X[:, None, :]), model.labels_)


def test_gak_multivariate_symmetry_and_normalization():
    """Multivariate GAK is symmetric, normalized, and supports unequal lengths."""
    x = np.array([[0.0, 1.0], [1.0, 0.5], [2.0, 1.5]])
    y = np.array([[0.5, 1.0], [1.5, 0.0], [2.0, 1.0], [3.0, 2.0]])
    sigma = 1.7

    xy = _gak(x, y, sigma)
    yx = _gak(y, x, sigma)

    assert np.isfinite(xy)
    assert xy == pytest.approx(yx, rel=1e-13)
    assert _gak(x, x, sigma) == pytest.approx(1.0, abs=1e-13)
    assert _gak(y, y, sigma) == pytest.approx(1.0, abs=1e-13)
    expected = _reference_gak(x, y, sigma) / np.sqrt(
        _reference_gak(x, x, sigma) * _reference_gak(y, y, sigma)
    )
    assert xy == pytest.approx(expected, rel=1e-13)


def test_kernel_k_means_named_sklearn_kernel():
    """A named scikit-learn kernel supports fitting and prediction."""
    X = _separated_univariate_data()
    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel="rbf",
        random_state=7,
    )

    model.fit(X)

    assert np.unique(model.labels_).size == 2
    assert model.predict(X).shape == (X.shape[0],)


def test_kernel_k_means_gak_n_jobs_consistency():
    """GAK clustering is consistent between serial and parallel execution."""
    X = _separated_univariate_data()
    serial = TimeSeriesKernelKMeans(
        n_clusters=2,
        random_state=7,
        n_jobs=1,
    ).fit(X)
    parallel = TimeSeriesKernelKMeans(
        n_clusters=2,
        random_state=7,
        n_jobs=2,
    ).fit(X)

    np.testing.assert_array_equal(serial.labels_, parallel.labels_)
    assert serial.inertia_ == pytest.approx(parallel.inertia_, rel=1e-13)
    np.testing.assert_array_equal(serial.predict(X), parallel.predict(X))


def test_custom_callable_kernel_compatibility():
    """A callable kernel remains unchanged and supports fit and prediction."""

    def linear_kernel(x, y, scale=1.0):
        return scale * np.dot(x, y)

    X = _separated_univariate_data()
    kernel_params = {"scale": 1.0}
    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel=linear_kernel,
        kernel_params=kernel_params,
        n_init=5,
        random_state=7,
    )

    model.fit(X)
    predictions = model.predict(X[:3])

    assert model.kernel is linear_kernel
    assert model.get_params()["kernel"] is linear_kernel
    assert model.kernel_params is kernel_params
    assert predictions.shape == (3,)
    assert model.predict_proba(X[:3]).shape == (3, 2)
    assert np.unique(model.labels_).size == 2


def test_kernel_distances_are_stable_at_small_scales():
    """Roundoff negatives remain in distances but are clipped for inertia only."""
    features = np.array([[1.05e-10], [1.0e-10], [1.1e-10]])
    psd_kernel = features @ features.T
    labels = np.zeros(features.shape[0], dtype=np.int64)
    distances, roundoff, _, _ = _compute_kernel_distances(
        psd_kernel, np.diag(psd_kernel), labels, n_clusters=1
    )

    assert np.isfinite(distances).all()
    assert distances[0, 0] < 0.0
    assert _compute_inertia(distances, roundoff, labels) >= 0.0
    assert distances[1, 0] > 0.0

    indefinite_kernel = 1e-20 * np.array([[1.0, 2.0], [2.0, 1.0]])
    indefinite_labels = np.array([0, 1])
    indefinite_distances, _, _, _ = _compute_kernel_distances(
        indefinite_kernel,
        np.diag(indefinite_kernel),
        indefinite_labels,
        n_clusters=2,
    )
    np.testing.assert_allclose(
        indefinite_distances[0, 1],
        -2e-20,
        rtol=8 * np.finfo(float).eps,
        atol=0.0,
    )


def test_kernel_k_means_precomputed_fit_predict():
    """Precomputed training and cross-kernel matrices support prediction."""
    X = _separated_univariate_data().reshape(6, -1)
    K = X @ X.T
    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel="precomputed",
        n_init=5,
        random_state=7,
    ).fit(K)

    predictions = model.predict(K[[0, 3]])
    assert predictions.shape == (2,)
    assert predictions[0] == model.labels_[0]
    assert predictions[1] == model.labels_[3]
    np.testing.assert_array_equal(
        model.predict(K[[0, 3]]),
        np.array([model.predict(K[[index]])[0] for index in (0, 3)]),
    )


def test_kernel_k_means_float32_input_is_promoted_for_precision():
    """Large linear-kernel offsets retain float64 clustering precision."""
    X64 = _separated_univariate_data(offset=100_000.0).reshape(6, -1)
    X32 = X64.astype(np.float32)
    model64 = TimeSeriesKernelKMeans(
        n_clusters=2, kernel="linear", random_state=7, n_init=5
    ).fit(X64)
    model32 = TimeSeriesKernelKMeans(
        n_clusters=2, kernel="linear", random_state=7, n_init=5
    ).fit(X32)

    np.testing.assert_array_equal(
        model32.labels_[:, None] == model32.labels_[None, :],
        model64.labels_[:, None] == model64.labels_[None, :],
    )
    assert model32.inertia_ == pytest.approx(model64.inertia_, rel=1e-12)
    assert model32.inertia_ >= 0.0
    np.testing.assert_array_equal(model32.predict(X32), model32.labels_)


def test_kernel_k_means_float16_input_is_promoted_before_numba():
    """Float16 data is converted before reaching Numba kernels."""
    X16 = _separated_univariate_data(dtype=np.float16)
    X64 = X16.astype(np.float64)
    params = {"n_clusters": 2, "kernel": "kdtw", "random_state": 7, "n_init": 5}
    model16 = TimeSeriesKernelKMeans(**params).fit(X16)
    model64 = TimeSeriesKernelKMeans(**params).fit(X64)

    np.testing.assert_array_equal(
        model16.labels_[:, None] == model16.labels_[None, :],
        model64.labels_[:, None] == model64.labels_[None, :],
    )
    np.testing.assert_array_equal(model16.predict(X16), model16.labels_)


def test_kernel_k_means_relative_tolerance_is_scale_invariant():
    """Rescaling a kernel does not change convergence or labels."""

    def scaled_linear(x, y, scale=1.0):
        return scale * np.dot(x, y)

    X = np.random.RandomState(0).randn(12, 2)
    base, scaled = (
        TimeSeriesKernelKMeans(
            n_clusters=2,
            kernel=scaled_linear,
            kernel_params={"scale": scale},
            random_state=7,
            n_init=1,
            tol=1e-4,
        ).fit(X)
        for scale in (1.0, 1e-16)
    )

    np.testing.assert_array_equal(base.labels_, scaled.labels_)
    assert base.n_iter_ == scaled.n_iter_ > 2


@pytest.mark.parametrize("length", [2, 4, 16])
def test_gak_identical_series_do_not_form_clusters(length):
    """Identical series cannot fill two clusters."""
    model = TimeSeriesKernelKMeans(n_clusters=2, random_state=0)
    with pytest.raises(ValueError, match="No valid clustering"):
        model.fit(np.zeros((6, 1, length)))


def test_gak_repeated_series_do_not_form_extra_clusters():
    """Two distinct repeated series cannot fill three clusters."""
    rng = np.random.default_rng(0)
    for seed in range(50):
        a, b = rng.normal(size=(2, 1, int(rng.integers(3, 30))))
        x, y = a.reshape(-1, 1), b.reshape(-1, 1)
        assert _gak(x, y, 2.0) == _gak(y, x, 2.0)
        model = TimeSeriesKernelKMeans(
            n_clusters=3, kernel_params={"sigma": 2.0}, random_state=seed
        )
        with pytest.raises(ValueError, match="No valid clustering"):
            model.fit(np.stack([a, b] * 3))


def test_gak_log_space_fallback_is_symmetric():
    """The log-space fallback is symmetric and exact for identical series."""
    x, y = np.random.default_rng(0).normal(scale=0.05, size=(2, 450, 1))
    assert np.isinf(_unnormalized_gak(x, x, 1.0))
    assert _gak(x, y, 1.0) == _gak(y, x, 1.0)
    assert _gak(x, x.copy(), 1.0) == 1.0


def test_kernel_k_means_small_numpy_integers():
    """Small NumPy integer parameters do not overflow."""
    X = np.random.RandomState(0).randn(200, 2)
    params = {"n_clusters": 2, "n_init": 13, "max_iter": 127}
    expected = TimeSeriesKernelKMeans(**params, kernel="linear", random_state=7).fit(X)
    small = {name: np.int8(value) for name, value in params.items()}
    model = TimeSeriesKernelKMeans(**small, kernel="linear", random_state=7).fit(X)

    np.testing.assert_array_equal(model.labels_, expected.labels_)
    assert isinstance(model.max_iter, np.int8)


@pytest.mark.parametrize(
    "name,value",
    [
        ("sigma", -1.0),
        ("sigma", 0.0),
        ("sigma", True),
        ("sigma", np.nan),
        ("epsilon", -0.5),
        ("epsilon", True),
        ("epsilon", np.inf),
    ],
)
def test_kernel_k_means_rejects_invalid_kdtw_parameters(name, value):
    """Invalid KDTW parameters raise a clear error."""
    model = TimeSeriesKernelKMeans(
        n_clusters=2, kernel="kdtw", kernel_params={name: value}
    )
    with pytest.raises(ValueError, match=f"KDTW {name}"):
        model.fit(_separated_univariate_data())


def test_kernel_k_means_kdtw_rejects_unsupported_parameters():
    """KDTW parameters cannot override the number of channels."""
    X = np.random.RandomState(0).randn(12, 3, 10)
    model = TimeSeriesKernelKMeans(
        n_clusters=2, kernel="kdtw", kernel_params={"n_channels": 1}
    )
    with pytest.raises(ValueError, match="Unsupported KDTW"):
        model.fit(X)


def test_kernel_k_means_kdtw_small_integer_epsilon():
    """Small NumPy integers do not overflow in the KDTW local kernel."""
    X = np.random.RandomState(0).randn(12, 3, 10)
    params = {"n_clusters": 2, "kernel": "kdtw", "n_init": 3, "random_state": 7}
    expected = TimeSeriesKernelKMeans(**params, kernel_params={"epsilon": 42.0}).fit(X)
    actual = TimeSeriesKernelKMeans(
        **params, kernel_params={"epsilon": np.int8(42)}
    ).fit(X)
    np.testing.assert_array_equal(actual.labels_, expected.labels_)
    np.testing.assert_allclose(actual.inertia_, expected.inertia_)


def test_kernel_k_means_kdtw_pickle():
    """A fitted KDTW model survives pickling."""
    X = _separated_univariate_data()
    model = TimeSeriesKernelKMeans(n_clusters=2, kernel="kdtw", random_state=7).fit(X)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_clusters": True},
        {"n_init": 1.5},
        {"max_iter": False},
        {"tol": np.inf},
        {"tol": np.nan},
    ],
)
def test_kernel_k_means_rejects_invalid_parameters(parameters):
    """Invalid integer and tolerance parameters raise a clear error."""
    model = TimeSeriesKernelKMeans(**parameters)
    with pytest.raises(ValueError):
        model.fit(_separated_univariate_data())


@pytest.mark.parametrize("sigma", [True, np.nan, 1e-200, 1e200])
def test_kernel_k_means_rejects_invalid_gak_sigma(sigma):
    """Boolean, underflowing, and overflowing GAK bandwidths are rejected."""
    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel="gak",
        kernel_params={"sigma": sigma},
    )
    with pytest.raises(ValueError, match="sigma"):
        model.fit(_separated_univariate_data())


def test_gak_remains_finite_for_long_series():
    """Log-space fallback handles a GAK that overflows in linear space."""
    x = np.zeros((410, 2))
    assert np.isinf(_unnormalized_gak(x, x, 1.0))
    assert _gak(x, x, 1.0) == pytest.approx(1.0)


def test_kernel_k_means_repeated_fit_is_deterministic():
    """Refitting with the same seed preserves labels and constructor parameters."""

    def linear_kernel(x, y, scale=1.0):
        return scale * np.dot(x, y)

    X = _separated_univariate_data()
    kernel_params = {"scale": 1.0}
    model = TimeSeriesKernelKMeans(
        n_clusters=2,
        kernel=linear_kernel,
        kernel_params=kernel_params,
        n_init=5,
        random_state=7,
    )

    model.fit(X)
    first_labels = model.labels_.copy()
    first_inertia = model.inertia_
    first_n_iter = model.n_iter_
    first_cluster_sizes = model._cluster_sizes.copy()
    first_kernel_sums = model._cluster_kernel_sums.copy()
    first_X_fit = model._X_fit.copy()

    model.fit(X)

    np.testing.assert_array_equal(model.labels_, first_labels)
    assert model.inertia_ == pytest.approx(first_inertia, rel=1e-14, abs=0.0)
    assert model.n_iter_ == first_n_iter
    np.testing.assert_array_equal(model._cluster_sizes, first_cluster_sizes)
    np.testing.assert_allclose(model._cluster_kernel_sums, first_kernel_sums)
    np.testing.assert_array_equal(model._X_fit, first_X_fit)
    assert model.kernel is linear_kernel
    assert model.kernel_params is kernel_params
    assert model.kernel_params == {"scale": 1.0}


def test_gak_matches_reference_value():
    """Normalized GAK matches a known univariate reference case."""
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[1.0], [2.0], [2.0], [3.0]])

    assert _gak(x, y, 2.0) == pytest.approx(0.839, abs=1e-3)


def test_kdtw_kernel_univariate():
    """Test kdtw kernel for univariate time series."""
    # Expected value from the original Matlab implementation:
    # https://people.irisa.fr/Pierre-Francois.Marteau/REDK/KDTW/KDTW.html
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.float64).reshape(-1, 1)
    y = np.array([5, 6, 7, 8, 9, 1, 2], dtype=np.float64).reshape(-1, 1)
    sigma = 0.125
    epsilon = 1e-20
    expected_distance = 1.2814e-102

    distance = _kdtw(x, y, sigma=sigma, epsilon=epsilon)
    np.testing.assert_allclose(expected_distance, distance, rtol=1e-4, atol=1e-106)
