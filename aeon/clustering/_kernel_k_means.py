"""Time series kernel kmeans."""

__maintainer__ = ["PiyushKumar74110"]
__all__ = ["TimeSeriesKernelKMeans"]

from collections.abc import Callable
from functools import partial

import numpy as np
from numba import njit, prange
from numpy.random import RandomState
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.utils import check_random_state

from aeon.clustering.base import BaseClusterer
from aeon.distances.pointwise._squared import squared_pairwise_distance
from aeon.utils.decorators.numba_threading import numba_thread_handler
from aeon.utils.validation import check_n_jobs


@njit(cache=True, fastmath=True)
def _kdtw_lk(x, y, local_kernel):
    channels = np.shape(x)[1]
    padding_vector = np.zeros((1, channels))

    x = np.concatenate((padding_vector, x), axis=0)
    y = np.concatenate((padding_vector, y), axis=0)

    x_timepoints, _ = np.shape(x)
    y_timepoints, _ = np.shape(y)

    cost_matrix = np.zeros((x_timepoints, y_timepoints))
    cumulative_dp_diag = np.zeros((x_timepoints, y_timepoints))
    diagonal_weights = np.zeros(max(x_timepoints, y_timepoints))

    min_timepoints = min(x_timepoints, y_timepoints)
    diagonal_weights[0] = 1.0
    for i in range(1, min_timepoints):
        diagonal_weights[i] = local_kernel[i - 1, i - 1]

    cost_matrix[0, 0] = 1
    cumulative_dp_diag[0, 0] = 1

    for i in range(1, x_timepoints):
        cost_matrix[i, 0] = cost_matrix[i - 1, 0] * local_kernel[i - 1, 0]
        cumulative_dp_diag[i, 0] = cumulative_dp_diag[i - 1, 0] * diagonal_weights[i]

    for j in range(1, y_timepoints):
        cost_matrix[0, j] = cost_matrix[0, j - 1] * local_kernel[0, j - 1]
        cumulative_dp_diag[0, j] = cumulative_dp_diag[0, j - 1] * diagonal_weights[j]

    for i in range(1, x_timepoints):
        for j in range(1, y_timepoints):
            local_cost = local_kernel[i - 1, j - 1]
            cost_matrix[i, j] = (
                cost_matrix[i - 1, j]
                + cost_matrix[i, j - 1]
                + cost_matrix[i - 1, j - 1]
            ) * local_cost
            if i == j:
                cumulative_dp_diag[i, j] = (
                    cumulative_dp_diag[i - 1, j - 1] * local_cost
                    + cumulative_dp_diag[i - 1, j] * diagonal_weights[i]
                    + cumulative_dp_diag[i, j - 1] * diagonal_weights[j]
                )
            else:
                cumulative_dp_diag[i, j] = (
                    cumulative_dp_diag[i - 1, j] * diagonal_weights[i]
                    + cumulative_dp_diag[i, j - 1] * diagonal_weights[j]
                )
    cost_matrix = cost_matrix + cumulative_dp_diag
    return cost_matrix[x_timepoints - 1, y_timepoints - 1]


def _kdtw(x, y, sigma=1.0, epsilon=1e-3):
    """
    Callable kernel function for KernelKMeans.

    Parameters
    ----------
    X: np.ndarray, of shape (n_timepoints, n_channels)
            First time series sample.
    y: np.ndarray, of shape (n_timepoints, n_channels)
            Second time series sample.
    sigma : float, default=1.0
        Parameter controlling the width of the exponential local kernel. Smaller sigma
        values lead to a sharper decay of similarity with increasing distance.
    epsilon : float, default=1e-3
        A small constant added for numerical stability to avoid zero values in the
        local kernel matrix.

    Notes
    -----
    Inspired by the original implementation
    https://github.com/pfmarteau/KDTW/tree/master
    Copyright (c) 2020 Pierre-François Marteau, MIT License

    Returns
    -------
    similarity : float
        A scalar value representing the computed KDTW similarity between the two time
        series. Higher values indicate greater similarity.
    """
    distance = squared_pairwise_distance(x, y)
    local_kernel = (np.exp(-distance / sigma) + epsilon) / (3 * (1 + epsilon))
    return _kdtw_lk(x, y, local_kernel)


def _kdtw_flat(x, y, n_channels, sigma=1.0, epsilon=1e-3):
    """Compute KDTW from series flattened in time-first order."""
    return _kdtw(
        x.reshape(-1, n_channels),
        y.reshape(-1, n_channels),
        sigma=sigma,
        epsilon=epsilon,
    )


def _validate_kdtw_params(sigma=1.0, epsilon=1e-3):
    """Reject KDTW parameters that give an invalid local kernel."""
    for name, value in (("sigma", sigma), ("epsilon", epsilon)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"KDTW {name} must be a number.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("KDTW sigma must be finite and positive.")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("KDTW epsilon must be finite and non-negative.")


@njit(cache=True)
def _log_unnormalized_gak(x, y, sigma):
    """Compute the log of the unnormalized global alignment kernel."""
    n_x, n_channels = x.shape
    n_y = y.shape[0]
    previous = np.full(n_y + 1, -np.inf)
    current = np.full(n_y + 1, -np.inf)
    previous[0] = 0.0
    denominator = 2.0 * sigma * sigma

    for i in range(n_x):
        current[:] = -np.inf
        for j in range(n_y):
            squared_distance = 0.0
            for channel in range(n_channels):
                difference = x[i, channel] - y[j, channel]
                squared_distance += difference * difference

            log_local = -squared_distance / denominator
            log_local -= np.log(2.0 - np.exp(log_local))

            top = previous[j + 1]
            left = current[j]
            diagonal = previous[j]
            maximum = max(top, left, diagonal)
            if maximum == -np.inf or log_local == -np.inf:
                current[j + 1] = -np.inf
                continue
            current[j + 1] = (
                log_local
                + maximum
                + np.log(
                    np.exp(diagonal - maximum)
                    + (np.exp(top - maximum) + np.exp(left - maximum))
                )
            )
        previous, current = current, previous

    return previous[n_y]


@njit(cache=True)
def _unnormalized_gak(x, y, sigma):
    """Compute unnormalized GAK in linear space."""
    n_x, n_channels = x.shape
    n_y = y.shape[0]
    previous = np.zeros(n_y + 1)
    current = np.zeros(n_y + 1)
    previous[0] = 1.0
    denominator = 2.0 * sigma * sigma

    for i in range(n_x):
        current[:] = 0.0
        for j in range(n_y):
            squared_distance = 0.0
            for channel in range(n_channels):
                difference = x[i, channel] - y[j, channel]
                squared_distance += difference * difference

            local = np.exp(-squared_distance / denominator)
            local /= 2.0 - local
            # Grouping keeps the result independent of argument order.
            current[j + 1] = local * (previous[j] + (previous[j + 1] + current[j]))
        previous, current = current, previous

    return previous[n_y]


@njit(cache=True)
def _is_safe_gak_value(value):
    """Return whether a linear-space GAK value is safe to normalize."""
    return np.isfinite(value) and 1e-300 < value < 1e300


@njit(cache=True, parallel=True)
def _gak_self_kernels_numba(X, sigma):
    n_cases = X.shape[0]
    values = np.empty(n_cases)
    log_values = np.empty(n_cases)

    for i in prange(n_cases):
        values[i] = _unnormalized_gak(X[i], X[i], sigma)
        if _is_safe_gak_value(values[i]):
            log_values[i] = 0.0
        else:
            log_values[i] = _log_unnormalized_gak(X[i], X[i], sigma)

    return values, log_values


@numba_thread_handler
def _gak_self_kernels(X, sigma, n_jobs):
    return _gak_self_kernels_numba(X, sigma)


@njit(cache=True)
def _normalized_gak_from_cache(x, y, sigma, x_value, x_log, y_value, y_log):
    xy_value = _unnormalized_gak(x, y, sigma)
    if (
        _is_safe_gak_value(xy_value)
        and _is_safe_gak_value(x_value)
        and _is_safe_gak_value(y_value)
    ):
        # Identical series must give exactly one, matching the training diagonal.
        if x_value == y_value:
            return xy_value / x_value
        return xy_value / (np.sqrt(x_value) * np.sqrt(y_value))

    xy_log = _log_unnormalized_gak(x, y, sigma)
    if _is_safe_gak_value(x_value):
        x_log = np.log(x_value)
    if _is_safe_gak_value(y_value):
        y_log = np.log(y_value)
    return np.exp(xy_log - 0.5 * (x_log + y_log))


@njit(cache=True, parallel=True)
def _gak_pairwise_numba(
    X,
    Y,
    sigma,
    X_values,
    X_logs,
    Y_values,
    Y_logs,
    symmetric,
):
    n_x = X.shape[0]
    n_y = Y.shape[0]
    result = np.empty((n_x, n_y))

    if symmetric:
        for i in prange(n_x):
            result[i, i] = 1.0
            for j in range(i + 1, n_y):
                value = _normalized_gak_from_cache(
                    X[i],
                    Y[j],
                    sigma,
                    X_values[i],
                    X_logs[i],
                    Y_values[j],
                    Y_logs[j],
                )
                result[i, j] = value
                result[j, i] = value
    else:
        for i in prange(n_x):
            for j in range(n_y):
                result[i, j] = _normalized_gak_from_cache(
                    X[i],
                    Y[j],
                    sigma,
                    X_values[i],
                    X_logs[i],
                    Y_values[j],
                    Y_logs[j],
                )

    return result


@numba_thread_handler
def _gak_pairwise(X, Y, sigma, n_jobs, X_self=None, Y_self=None, symmetric=False):
    if Y is None:
        Y = X
        symmetric = True
    if X_self is None:
        X_self = _gak_self_kernels_numba(X, sigma)
    if symmetric:
        Y_self = X_self
    elif Y_self is None:
        Y_self = _gak_self_kernels_numba(Y, sigma)

    return _gak_pairwise_numba(
        X,
        Y,
        sigma,
        X_self[0],
        X_self[1],
        Y_self[0],
        Y_self[1],
        symmetric,
    )


@njit(cache=True)
def _gak(x, y, sigma):
    """Compute normalized GAK, falling back to log space for extreme values."""
    x_value = _unnormalized_gak(x, x, sigma)
    y_value = _unnormalized_gak(y, y, sigma)
    x_log = 0.0
    y_log = 0.0
    if not _is_safe_gak_value(x_value):
        x_log = _log_unnormalized_gak(x, x, sigma)
    if not _is_safe_gak_value(y_value):
        y_log = _log_unnormalized_gak(y, y, sigma)
    return _normalized_gak_from_cache(x, y, sigma, x_value, x_log, y_value, y_log)


def _estimate_sigma_gak(X, random_state, n_samples=100):
    points = X.transpose(0, 2, 1).reshape(-1, X.shape[1])
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] == 0:
        raise ValueError("Cannot estimate GAK sigma from data without finite values.")

    replace = points.shape[0] < n_samples
    indices = random_state.choice(points.shape[0], size=n_samples, replace=replace)
    sigma = np.median(pdist(points[indices])) * np.sqrt(X.shape[2])
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(
            "The automatically estimated GAK sigma must be positive. "
            "Provide a positive sigma in kernel_params."
        )
    return float(sigma)


@njit(cache=True)
def _compute_kernel_distances(K, diagonal, labels, n_clusters):
    """Compute exact kernel k-means distances for a current partition."""
    n_cases = K.shape[0]
    sizes = np.zeros(n_clusters, dtype=np.int64)
    within_sums = np.zeros(n_clusters, dtype=np.float64)
    cross_sums = np.zeros((n_cases, n_clusters), dtype=np.float64)

    for i in range(n_cases):
        sizes[labels[i]] += 1
        for j in range(n_cases):
            cluster = labels[j]
            cross_sums[i, cluster] += K[i, j]
        within_sums[labels[i]] += cross_sums[i, labels[i]]

    distances = np.empty((n_cases, n_clusters), dtype=np.float64)
    roundoff = np.empty((n_cases, n_clusters), dtype=np.float64)
    within_terms = np.empty(n_clusters, dtype=np.float64)
    for cluster in range(n_clusters):
        within_terms[cluster] = within_sums[cluster] / (sizes[cluster] * sizes[cluster])

    for i in range(n_cases):
        for cluster in range(n_clusters):
            size = sizes[cluster]
            cross_term = 2.0 * cross_sums[i, cluster] / size
            within_term = within_terms[cluster]
            distances[i, cluster] = diagonal[i] - cross_term + within_term
            scale = max(abs(diagonal[i]), abs(cross_term), abs(within_term))
            roundoff[i, cluster] = (
                8.0 * np.finfo(np.float64).eps * max(1, n_cases * n_cases) * scale
            )

    return distances, roundoff, sizes, within_sums


@njit(cache=True)
def _compute_inertia(distances, roundoff, labels):
    """Sum assigned squared distances while clipping only roundoff negatives."""
    inertia = 0.0
    for i in range(labels.size):
        distance = distances[i, labels[i]]
        if distance < 0.0 and distance > -roundoff[i, labels[i]]:
            distance = 0.0
        inertia += distance
    return inertia


@njit(cache=True)
def _compute_prediction_distances(K, labels, sizes, within_sums):
    """Compute distances from new cases to fitted kernel clusters."""
    n_cases = K.shape[0]
    n_train = K.shape[1]
    n_clusters = sizes.shape[0]
    cross_sums = np.zeros((n_cases, n_clusters), dtype=np.float64)

    for i in range(n_cases):
        for j in range(n_train):
            cross_sums[i, labels[j]] += K[i, j]

    distances = np.empty((n_cases, n_clusters), dtype=np.float64)
    for i in range(n_cases):
        for cluster in range(n_clusters):
            size = sizes[cluster]
            cross_term = 2.0 * cross_sums[i, cluster] / size
            within_term = within_sums[cluster] / (size * size)
            distances[i, cluster] = -cross_term + within_term

    return distances


class _EmptyClusterError(Exception):
    """Raised when an initialization produces an empty cluster."""


class TimeSeriesKernelKMeans(BaseClusterer):
    """Kernel k-means clustering for time series.

    Parameters
    ----------
    n_clusters: int, default=8
        The number of clusters to form.
    kernel : string or callable, default="gak"
        The kernel should either be "gak", in which case the Global Alignment
        Kernel from [2]_ is used, "kdtw", or a value accepted by
        :func:`sklearn.metrics.pairwise.pairwise_kernels`. The value
        ``"precomputed"`` accepts a kernel matrix directly.
    n_init: int, default=10
        Number of times the k-means algorithm will be run with different
        centroid seeds. The final result will be the best output of ``n_init``
        consecutive runs in terms of inertia.
    kernel_params : dict or None (default: None)
        Kernel parameters to be passed to the kernel function.
        For Global Alignment Kernel, ``sigma`` sets the bandwidth and defaults to 1.
        Set it to ``"auto"`` to estimate the bandwidth from sampled training points.
        Results can be sensitive to ``sigma``. If it is small relative to the
        distances between series, the kernel matrix approaches the identity and the
        clustering may be uninformative.
        For KDTW, ``sigma`` and ``epsilon`` are passed to its local kernel.
        ``kernel="precomputed"`` expects a square training kernel matrix and
        cross-kernel matrices in ``predict``.
    max_iter: int, default=300
        Maximum number of iterations of the k-means algorithm for a single
        run.
    tol : float, default=1e-4
        Relative tolerance on the change in inertia between consecutive iterations.
    verbose: bool, default=False
        Verbosity mode.
    n_jobs : int or None, default=1
        The number of jobs to run in parallel for kernel matrix computations.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See scikit-learn's
        `Glossary <https://scikit-learn.org/stable/glossary.html#term-n_jobs>`_
        for more details.
    random_state: int or np.random.RandomState instance or None, default=None
        Determines random number generation for centroid initialization.

    Attributes
    ----------
    kernel_ : string or callable
        The kernel resolved during ``fit``. This is identical to ``kernel``
        unless ``kernel="kdtw"``, in which case it is the callable used
        internally to compute the KDTW similarity.
    labels_: np.ndarray (1d array of shape (n_cases,))
        Labels indicating the cluster index assigned to each time series.
    inertia_: float
        Sum of squared distances of samples to their assigned kernel cluster.
    n_iter_: int
        Number of iterations run.
    sigma_gak_ : float or None
        The GAK bandwidth used during fitting, or ``None`` for other kernels.

    References
    ----------
    .. [1] Kernel k-means, Spectral Clustering and Normalized Cuts. Inderjit S.
           Dhillon, Yuqiang Guan, Brian Kulis. KDD 2004.
    .. [2] Fast Global Alignment Kernels. Marco Cuturi. ICML 2011.

    Examples
    --------
    >>> from aeon.clustering import TimeSeriesKernelKMeans
    >>> from aeon.datasets import load_basic_motions
    >>> # Load data
    >>> X_train, y_train = load_basic_motions(split="train")
    >>> X_test, y_test = load_basic_motions(split="test")
    >>> X_train, X_test = X_train[:10], X_test[:10]
    >>> # Example of KernelKMeans Clustering
    >>> kkm = TimeSeriesKernelKMeans(n_clusters=3, kernel='rbf')  # doctest: +SKIP
    >>> kkm.fit(X_train)  # doctest: +SKIP
    TimeSeriesKernelKMeans(kernel='rbf', n_clusters=3)
    >>> preds = kkm.predict(X_test)  # doctest: +SKIP
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
    }

    def __init__(
        self,
        n_clusters: int = 8,
        kernel: str | Callable = "gak",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        kernel_params: dict | None = None,
        verbose: bool = False,
        n_jobs: int | None = 1,
        random_state: int | RandomState | None = None,
    ):
        self.kernel = kernel
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.kernel_params = kernel_params
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.n_clusters = n_clusters

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

        self._X_fit = None
        self._cluster_sizes = None
        self._cluster_kernel_sums = None
        self._gak_training_self_ = None
        self.sigma_gak_ = None

        super().__init__()

    def _fit(self, X, y=None):
        """Fit time series clusterer to training data.

        Parameters
        ----------
        X: np.ndarray, of shape (n_cases, n_channels, n_timepoints) or
                (n_cases, n_timepoints)
            A collection of time series instances.
        y: ignored, exists for API consistency reasons.

        Returns
        -------
        self:
            Fitted estimator.
        """
        X = np.asarray(X, dtype=np.float64)
        self._validate_parameters()
        self._n_jobs = check_n_jobs(self.n_jobs)
        random_state = check_random_state(self.random_state)
        if self.n_clusters > X.shape[0]:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot be larger than "
                f"n_cases ({X.shape[0]})."
            )

        kernel_params = {} if self.kernel_params is None else self.kernel_params.copy()
        self.kernel_ = self.kernel
        if self.kernel == "kdtw":
            unexpected_params = set(kernel_params).difference({"sigma", "epsilon"})
            if unexpected_params:
                raise ValueError(
                    "Unsupported KDTW kernel parameter(s): "
                    f"{sorted(str(param) for param in unexpected_params)}."
                )
            _validate_kdtw_params(**kernel_params)
            kernel_params = {k: float(v) for k, v in kernel_params.items()}
            self.kernel_ = partial(_kdtw_flat, n_channels=X.shape[1])

        self.sigma_gak_ = None
        self._gak_training_self_ = None
        if self.kernel == "gak":
            unexpected_params = set(kernel_params).difference({"sigma"})
            if unexpected_params:
                raise ValueError(
                    "Unsupported GAK kernel parameter(s): "
                    f"{sorted(str(param) for param in unexpected_params)}."
                )
            sigma = kernel_params.get("sigma", 1.0)
            if sigma == "auto":
                sigma = _estimate_sigma_gak(X, random_state)
            if isinstance(sigma, (bool, np.bool_)) or not isinstance(
                sigma, (int, float, np.integer, np.floating)
            ):
                raise ValueError("GAK sigma must be a positive number or 'auto'.")
            sigma = float(sigma)
            denominator = 2.0 * sigma * sigma
            if (
                not np.isfinite(sigma)
                or sigma <= 0
                or not np.isfinite(denominator)
                or denominator <= 0
            ):
                raise ValueError("GAK sigma must be a positive number.")
            self.sigma_gak_ = sigma
            self._kernel_params = {"sigma": self.sigma_gak_}
        else:
            self._kernel_params = kernel_params

        if self.kernel == "gak":
            X_time_first = np.ascontiguousarray(X.transpose(0, 2, 1))
            self._gak_training_self_ = _gak_self_kernels(
                X_time_first, self.sigma_gak_, self._n_jobs
            )
            K = self._compute_kernel_matrix(
                X,
                X_self=self._gak_training_self_,
                symmetric=True,
            )
        else:
            K = self._compute_kernel_matrix(X)
        if not np.isfinite(K).all():
            raise ValueError("The kernel returned non-finite values.")
        if K.shape != (X.shape[0], X.shape[0]):
            raise ValueError("The training kernel matrix must be square.")
        diagonal = np.diag(K).copy()
        best_labels = None
        best_inertia = np.inf
        best_n_iter = 0
        best_sizes = None
        best_kernel_sums = None
        n_successful = 0
        n_init = int(self.n_init)
        max_attempts = max(10, n_init * 10)

        for _ in range(max_attempts):
            if n_successful >= n_init:
                break
            labels = self._initial_labels(X.shape[0], random_state)
            try:
                labels, inertia, n_iter, sizes, kernel_sums = self._fit_one_init(
                    K, diagonal, labels
                )
            except _EmptyClusterError:
                if self.verbose:
                    print("Retrying after an empty cluster.")  # noqa: T001, T201
                continue

            n_successful += 1
            if inertia < best_inertia:
                best_labels = labels.copy()
                best_inertia = inertia
                best_n_iter = n_iter
                best_sizes = sizes
                best_kernel_sums = kernel_sums

        if best_labels is None:
            raise ValueError(
                "No valid clustering was found. Try reducing n_clusters or "
                "adjusting the kernel parameters."
            )

        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        self.n_iter_ = best_n_iter
        self._cluster_sizes = best_sizes
        self._cluster_kernel_sums = best_kernel_sums
        self._X_fit = None if self.kernel == "precomputed" else X.copy()

    def _validate_parameters(self):
        for name in ("n_clusters", "n_init", "max_iter"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise ValueError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be greater than zero.")

        if isinstance(self.tol, (bool, np.bool_)) or not isinstance(
            self.tol, (int, float, np.integer, np.floating)
        ):
            raise ValueError("tol must be a finite non-negative number.")
        if not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be a finite non-negative number.")

    def _compute_kernel_matrix(
        self, X, Y=None, X_self=None, Y_self=None, symmetric=False
    ):
        X_time_first = X.transpose(0, 2, 1)
        if Y is not None:
            Y_time_first = Y.transpose(0, 2, 1)
        else:
            Y_time_first = X_time_first

        if self.kernel == "gak":
            return _gak_pairwise(
                np.ascontiguousarray(X_time_first),
                np.ascontiguousarray(Y_time_first),
                self.sigma_gak_,
                self._n_jobs,
                X_self,
                Y_self,
                symmetric,
            )

        X_flat = np.ascontiguousarray(X_time_first.reshape(X.shape[0], -1))
        Y_flat = (
            X_flat
            if Y is None
            else np.ascontiguousarray(Y_time_first.reshape(Y.shape[0], -1))
        )
        if self.kernel == "precomputed":
            return X_flat
        return pairwise_kernels(
            X_flat,
            Y_flat,
            metric=self.kernel_,
            n_jobs=self._n_jobs,
            **self._kernel_params,
        )

    def _initial_labels(self, n_cases, random_state):
        n_clusters = int(self.n_clusters)
        order = random_state.permutation(n_cases)
        labels = np.empty(n_cases, dtype=np.int64)
        labels[order[:n_clusters]] = np.arange(n_clusters)
        if n_cases > n_clusters:
            labels[order[n_clusters:]] = random_state.randint(
                n_clusters, size=n_cases - n_clusters
            )
        return labels

    def _fit_one_init(self, K, diagonal, labels):
        n_clusters = int(self.n_clusters)
        max_iter = int(self.max_iter)
        previous_inertia = np.inf
        distances, roundoff, sizes, kernel_sums = _compute_kernel_distances(
            K, diagonal, labels, n_clusters
        )
        for n_iter in range(1, max_iter + 1):
            new_labels = distances.argmin(axis=1)
            if np.unique(new_labels).size != n_clusters:
                raise _EmptyClusterError

            if np.array_equal(new_labels, labels):
                inertia = float(_compute_inertia(distances, roundoff, labels))
                if self.verbose:
                    print(f"{inertia:.6f}", end=" --> ")  # noqa: T001, T201
                    print()  # noqa: T201
                return labels, inertia, n_iter, sizes, kernel_sums

            new_distances, new_roundoff, sizes, kernel_sums = _compute_kernel_distances(
                K, diagonal, new_labels, n_clusters
            )
            inertia = float(_compute_inertia(new_distances, new_roundoff, new_labels))
            if self.verbose:
                print(f"{inertia:.6f}", end=" --> ")  # noqa: T001, T201
            inertia_scale = max(abs(previous_inertia), abs(inertia))
            converged = inertia_scale == 0.0 or (
                np.isfinite(previous_inertia)
                and abs(previous_inertia - inertia) < self.tol * inertia_scale
            )
            labels = new_labels
            distances = new_distances
            roundoff = new_roundoff
            if converged:
                if self.verbose:
                    print()  # noqa: T201
                return labels, inertia, n_iter, sizes, kernel_sums
            previous_inertia = inertia

        if self.verbose:
            print()  # noqa: T201
        return labels, inertia, max_iter, sizes, kernel_sums

    def _predict(self, X, y=None) -> np.ndarray:
        """Predict the closest cluster each sample in X belongs to.

        Parameters
        ----------
        X: np.ndarray, of shape (n_cases, n_channels, n_timepoints) or
                (n_cases, n_timepoints)
            A collection of time series instances.
        y: ignored, exists for API consistency reasons.

        Returns
        -------
        np.ndarray (1d array of shape (n_cases,))
            Index of the cluster each time series in X belongs to.
        """
        X = np.asarray(X, dtype=np.float64)
        if self.kernel == "gak":
            X_time_first = np.ascontiguousarray(X.transpose(0, 2, 1))
            query_self = _gak_self_kernels(X_time_first, self.sigma_gak_, self._n_jobs)
            K = self._compute_kernel_matrix(
                X,
                self._X_fit,
                X_self=query_self,
                Y_self=self._gak_training_self_,
            )
        else:
            K = self._compute_kernel_matrix(X, self._X_fit)
        if not np.isfinite(K).all():
            raise ValueError("The kernel returned non-finite values.")
        distances = _compute_prediction_distances(
            K,
            self.labels_,
            self._cluster_sizes,
            self._cluster_kernel_sums,
        )
        return distances.argmin(axis=1)

    @classmethod
    def _get_test_params(cls, parameter_set="default") -> dict:
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.


        Returns
        -------
        params : dict or list of dict, default={}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        return {
            "n_clusters": 2,
            "kernel": "gak",
            "n_init": 1,
            "max_iter": 1,
            "tol": 0.0001,
        }
