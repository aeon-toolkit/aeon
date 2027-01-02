"""Time Warp Edit (TWE) distance between two time series."""

__maintainer__ = []


import warnings

import numpy as np
from numba import njit, objmode, prange
from numba.typed import List as NumbaList

from aeon.distances.elastic._alignment_paths import compute_min_return_path
from aeon.distances.elastic._bounding_matrix import create_bounding_matrix
from aeon.distances.elastic._validation import _check_non_negative
from aeon.distances.pointwise._euclidean import _univariate_euclidean_distance
from aeon.utils.conversion._convert_collection import _convert_collection_to_numba_list
from aeon.utils.decorators.numba_threading import numba_thread_handler
from aeon.utils.validation.collection import (
    _check_pairwise_n_channels,
    _is_numpy_list_multivariate,
)


# TODO: remove TWE bounding parameters in v1.8.0
def _warn_bounding_deprecated(stacklevel=2):
    warnings.warn(
        "The 'window' and 'itakura_max_slope' parameters are deprecated for TWE "
        "and will be removed in v1.8.0. Bounding constraints are not part of the "
        "standard TWE algorithm.",
        FutureWarning,
        stacklevel=stacklevel,
    )


@njit(cache=True, fastmath=True)
def twe_distance(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    nu: float = 0.001,
    lmbda: float = 1.0,
    itakura_max_slope: float | None = None,
) -> float:
    r"""Compute the TWE distance between two time series.

    Proposed in [1]_, the Time Warp Edit (TWE) distance is a distance method for time
    series matching with time 'elasticity'. For two series, possibly of unequal length,
    :math:`\mathbf{x}=\{x_1,x_2,\ldots,x_n\}` and
    :math:`\mathbf{y}=\{y_1,y_2, \ldots,y_m\}` TWE works by iterating over series
    lengths $n$ and $m$ to find the cost matrix $D$ as follows.

    .. math::
        match  &=  D_{i-1,j-1}+ d({x_{i},y_{j}})+d({x_{i-1},y_{j-1}}) +2\nu(|i-j|) \\
        delete &=  D_{i-1,j}+d(x_{i},x_{i-1}) + \lambda+\nu \\
        insert &= D_{i,j-1}+d(y_{j},y_{j-1}) + \lambda+\nu \\
        D_{i,j} &= min(match,insert, delete)

    Where :math:`\nu` and :math:`\lambda` are parameters and $d$ is a pointwise
    distance function. The TWE distance is then the final value, $D(n,m)$. TWE
    combines warping and edit distance. Warping is controlled by the `stiffness`
    parameter :math:`\nu` (called ``nu``).  Stiffness enforces a multiplicative
    penalty on the distance between matched points in a way that is similar to
    weighted DTW, where $\nu = 0$ gives no warping penalty. The edit penalty,
    :math:`\lambda` (called ``lmbda``), is applied to both the ``delete`` and
    ``insert`` operations to penalise moving off the diagonal.

    TWE is a metric.

    Parameters
    ----------
    x : np.ndarray
        First time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    y : np.ndarray
        Second time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    window : int, default=None
        Window size. If None, the window size is set to the length of the
        shortest time series.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.
    nu : float, default=0.001
        A non-negative constant called the stiffness, which penalises moves off the
        diagonal Must be > 0.
    lmbda : float, default=1.0
        A constant penalty for insert or delete operations. Must be >= 1.0.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.

    Returns
    -------
    float
        TWE distance between x and y.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays, or if nu or lmbda is negative or NaN.

    References
    ----------
    .. [1] Marteau, P.; F. (2009). Time Warp Edit Distance with Stiffness Adjustment
    for Time Series Matching. IEEE Transactions on Pattern Analysis and Machine
    Intelligence. 31 (2): 306–318.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import twe_distance
    >>> x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    >>> y = np.array([[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]])
    >>> twe_distance(x, y)
    46.017999999999994
    """
    _check_non_negative(nu, "nu")
    _check_non_negative(lmbda, "lmbda")
    if window is not None or itakura_max_slope is not None:
        with objmode():
            _warn_bounding_deprecated()

    if x.ndim == 1 and y.ndim == 1:
        _x = np.ascontiguousarray(x).reshape((1, x.shape[0]))
        _y = np.ascontiguousarray(y).reshape((1, y.shape[0]))
        if window is None and itakura_max_slope is None:
            return _twe_distance_unbounded(_pad_arrs(_x), _pad_arrs(_y), nu, lmbda)
        bounding_matrix = create_bounding_matrix(
            _x.shape[1], _y.shape[1], window, itakura_max_slope
        )
        return _twe_distance(_pad_arrs(_x), _pad_arrs(_y), bounding_matrix, nu, lmbda)
    if x.ndim == 2 and y.ndim == 2:
        if window is None and itakura_max_slope is None:
            return _twe_distance_unbounded(_pad_arrs(x), _pad_arrs(y), nu, lmbda)
        bounding_matrix = create_bounding_matrix(
            x.shape[1], y.shape[1], window, itakura_max_slope
        )
        return _twe_distance(_pad_arrs(x), _pad_arrs(y), bounding_matrix, nu, lmbda)
    raise ValueError("x and y must be 1D or 2D")


@njit(cache=True, fastmath=True)
def twe_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    nu: float = 0.001,
    lmbda: float = 1.0,
    itakura_max_slope: float | None = None,
) -> np.ndarray:
    """Compute the TWE cost matrix between two time series.

    Parameters
    ----------
    x : np.ndarray
        First time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    y : np.ndarray
        Second time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    window: int, default=None
        Window size. If None, the window size is set to the length of the
        shortest time series.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.
    nu : float, default=0.001
        A non-negative constant which characterizes the stiffness of the elastic
        twe method. Must be > 0.
    lmbda : float, default=1.0
        A constant penalty that punishes the editing efforts. Must be >= 1.0.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.

    Returns
    -------
    np.ndarray (n_timepoints_x, n_timepoints_y)
        TWE cost matrix between x and y.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays, or if nu or lmbda is negative or NaN.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import twe_cost_matrix
    >>> x = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    >>> y = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    >>> twe_cost_matrix(x, y)
    array([[ 0.   ,  2.001,  4.002,  6.003,  8.004, 10.005, 12.006, 14.007],
           [ 2.001,  0.   ,  2.001,  4.002,  6.003,  8.004, 10.005, 12.006],
           [ 4.002,  2.001,  0.   ,  2.001,  4.002,  6.003,  8.004, 10.005],
           [ 6.003,  4.002,  2.001,  0.   ,  2.001,  4.002,  6.003,  8.004],
           [ 8.004,  6.003,  4.002,  2.001,  0.   ,  2.001,  4.002,  6.003],
           [10.005,  8.004,  6.003,  4.002,  2.001,  0.   ,  2.001,  4.002],
           [12.006, 10.005,  8.004,  6.003,  4.002,  2.001,  0.   ,  2.001],
           [14.007, 12.006, 10.005,  8.004,  6.003,  4.002,  2.001,  0.   ]])
    """
    _check_non_negative(nu, "nu")
    _check_non_negative(lmbda, "lmbda")
    if window is not None or itakura_max_slope is not None:
        with objmode():
            _warn_bounding_deprecated()

    if x.ndim == 1 and y.ndim == 1:
        _x = np.ascontiguousarray(x).reshape((1, x.shape[0]))
        _y = np.ascontiguousarray(y).reshape((1, y.shape[0]))
        bounding_matrix = create_bounding_matrix(
            _x.shape[1], _y.shape[1], window, itakura_max_slope
        )
        return _twe_cost_matrix(
            _pad_arrs(_x), _pad_arrs(_y), bounding_matrix, nu, lmbda
        )
    if x.ndim == 2 and y.ndim == 2:
        bounding_matrix = create_bounding_matrix(
            x.shape[1], y.shape[1], window, itakura_max_slope
        )
        return _twe_cost_matrix(_pad_arrs(x), _pad_arrs(y), bounding_matrix, nu, lmbda)
    raise ValueError("x and y must be 1D or 2D")


@njit(cache=True, fastmath=True)
def _twe_distance(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, nu: float, lmbda: float
) -> float:
    """Compute the TWE distance between two (padded) time series.

    This is optimized for memory usage by using a two-row buffer
    (O(min(N, M)) space) instead of allocating the full O(NM) cost matrix.
    ``x`` and ``y`` are expected to already be padded with a leading zero.
    """
    # Iterate over the larger dimension to minimize the size of the row buffers.
    # TWE is symmetric (the delete/insert terms swap and the match term is
    # symmetric), so swapping x and y and transposing the bounding matrix leaves
    # the distance unchanged. The swap is a call with swapped arguments rather
    # than a reassignment, which Numba cannot type when x and y have different
    # dtypes.
    if x.shape[1] < y.shape[1]:
        return _twe_distance_impl(y, x, bounding_matrix.T, nu, lmbda)
    return _twe_distance_impl(x, y, bounding_matrix, nu, lmbda)


@njit(cache=True, fastmath=True)
def _twe_distance_impl(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, nu: float, lmbda: float
) -> float:
    x_size = x.shape[1]
    y_size = y.shape[1]
    del_add = nu + lmbda
    del_y_cost = _twe_deletion_costs(y, del_add)

    prev = np.full(y_size, np.inf)
    curr = np.full(y_size, np.inf)

    # Row 0 of the padded cost matrix: only [0, 0] is 0, the rest stay inf.
    prev[0] = 0.0

    for i in range(1, x_size):
        # The cost of deleting x[i] does not depend on j.
        del_x_cost = _univariate_euclidean_distance(x[:, i - 1], x[:, i]) + del_add
        # Column 0 of the padded cost matrix is inf for every row i >= 1.
        curr[0] = np.inf
        for j in range(1, y_size):
            if bounding_matrix[i - 1, j - 1]:
                # Deletion in x (from the row above)
                del_x = prev[j] + del_x_cost
                # Deletion in y (from the cell to the left)
                del_y = curr[j - 1] + del_y_cost[j]
                # Match (from the diagonal)
                match = (
                    prev[j - 1]
                    + _univariate_euclidean_distance(x[:, i], y[:, j])
                    + _univariate_euclidean_distance(x[:, i - 1], y[:, j - 1])
                    + nu * (abs(i - j) + abs((i - 1) - (j - 1)))
                )
                curr[j] = min(del_x, del_y, match)
            else:
                curr[j] = np.inf
        # Ping-pong the buffers: the row just written (curr) becomes prev, and
        # the stale buffer is recycled (its column 0 is reset at the loop top).
        prev, curr = curr, prev

    return prev[y_size - 1]


@njit(cache=True, fastmath=True)
def _twe_distance_unbounded(
    x: np.ndarray, y: np.ndarray, nu: float, lmbda: float
) -> float:
    """Compute unbounded TWE with two rolling rows and no bounding matrix."""
    # See _twe_distance for why this is not an in-place swap.
    if x.shape[1] < y.shape[1]:
        return _twe_distance_unbounded_impl(y, x, nu, lmbda)
    return _twe_distance_unbounded_impl(x, y, nu, lmbda)


@njit(cache=True, fastmath=True)
def _twe_distance_unbounded_impl(
    x: np.ndarray, y: np.ndarray, nu: float, lmbda: float
) -> float:
    if x.shape[0] == 1 and y.shape[0] == 1:
        return _twe_univariate_unbounded(x[0], y[0], nu, lmbda)
    xt = np.ascontiguousarray(x.T)
    yt = np.ascontiguousarray(y.T)
    return _twe_multivariate_unbounded(xt, yt, nu, lmbda)


@njit(cache=True, fastmath=True)
def _twe_univariate_unbounded(
    x: np.ndarray, y: np.ndarray, nu: float, lmbda: float
) -> float:
    # Scalar differences are cheaper than maintaining another pair of rows.
    x_size = x.shape[0]
    y_size = y.shape[0]
    del_add = nu + lmbda
    two_nu = 2.0 * nu
    del_y_cost = np.empty(y_size)
    for j in range(1, y_size):
        del_y_cost[j] = abs(y[j - 1] - y[j]) + del_add
    prev = np.full(y_size, np.inf)
    curr = np.empty(y_size)
    prev[0] = 0.0
    for i in range(1, x_size):
        xi = x[i]
        xim1 = x[i - 1]
        del_x_cost = abs(xim1 - xi) + del_add
        curr[0] = np.inf
        left = np.inf
        for j in range(1, y_size):
            match = (
                prev[j - 1]
                + abs(xi - y[j])
                + abs(xim1 - y[j - 1])
                + two_nu * abs(i - j)
            )
            del_x = prev[j] + del_x_cost
            del_y = left + del_y_cost[j]
            left = min(del_x, del_y, match)
            curr[j] = left
        prev, curr = curr, prev
    return prev[y_size - 1]


@njit(cache=True, fastmath=True, inline="always")
def _twe_point_distance(x: np.ndarray, i: int, y: np.ndarray, j: int) -> float:
    # Time-major arrays keep the channel reduction contiguous without column views.
    total = 0.0
    for c in range(min(x.shape[1], y.shape[1])):
        difference = x[i, c] - y[j, c]
        total += difference * difference
    return np.sqrt(total)


@njit(cache=True, fastmath=True)
def _twe_multivariate_unbounded(
    x: np.ndarray, y: np.ndarray, nu: float, lmbda: float
) -> float:
    x_size = x.shape[0]
    y_size = y.shape[0]
    del_add = nu + lmbda
    two_nu = 2.0 * nu
    del_y_cost = np.empty(y_size)
    for j in range(1, y_size):
        del_y_cost[j] = _twe_point_distance(y, j - 1, y, j) + del_add
    prev = np.full(y_size, np.inf)
    curr = np.empty(y_size)
    dprev = np.empty(y_size)
    dcurr = np.empty(y_size)
    for j in range(y_size):
        dprev[j] = _twe_point_distance(x, 0, y, j)
    prev[0] = 0.0
    for i in range(1, x_size):
        del_x_cost = _twe_point_distance(x, i - 1, x, i) + del_add
        dcurr[0] = _twe_point_distance(x, i, y, 0)
        curr[0] = np.inf
        left = np.inf
        for j in range(1, y_size):
            d = _twe_point_distance(x, i, y, j)
            dcurr[j] = d
            match = prev[j - 1] + d + dprev[j - 1] + two_nu * abs(i - j)
            del_x = prev[j] + del_x_cost
            del_y = left + del_y_cost[j]
            left = min(del_x, del_y, match)
            curr[j] = left
        prev, curr = curr, prev
        dprev, dcurr = dcurr, dprev
    return prev[y_size - 1]


@njit(cache=True, fastmath=True)
def _twe_deletion_costs(x: np.ndarray, del_add: float) -> np.ndarray:
    """Return the cost of deleting each time point of a padded series.

    Entry ``j`` is the cost of deleting ``x[:, j]``, for ``j >= 1``. It does not
    depend on the other series, so the kernels compute it once per call rather
    than once per cost matrix cell. Entry 0 is unused.
    """
    costs = np.zeros(x.shape[1])
    for j in range(1, x.shape[1]):
        costs[j] = _univariate_euclidean_distance(x[:, j - 1], x[:, j]) + del_add
    return costs


@njit(cache=True, fastmath=True)
def _twe_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, nu: float, lmbda: float
) -> np.ndarray:
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.full((x_size, y_size), np.inf)
    cost_matrix[0, 0] = 0.0

    del_add = nu + lmbda
    # Reuse deletion norms while preserving the original addition order.
    del_x_costs = _twe_deletion_costs(x, 0.0)
    del_y_costs = _twe_deletion_costs(y, 0.0)

    for i in range(1, x_size):
        for j in range(1, y_size):
            if bounding_matrix[i - 1, j - 1]:
                # Deletion in x
                del_x_squared_dist = del_x_costs[i]
                del_x = cost_matrix[i - 1, j] + del_x_squared_dist + del_add
                # Deletion in y
                del_y_squared_dist = del_y_costs[j]
                del_y = cost_matrix[i, j - 1] + del_y_squared_dist + del_add

                # Match
                match_same_squared_d = _univariate_euclidean_distance(x[:, i], y[:, j])
                match_prev_squared_d = _univariate_euclidean_distance(
                    x[:, i - 1], y[:, j - 1]
                )
                match = (
                    cost_matrix[i - 1, j - 1]
                    + match_same_squared_d
                    + match_prev_squared_d
                    + nu * (abs(i - j) + abs((i - 1) - (j - 1)))
                )

                cost_matrix[i, j] = min(del_x, del_y, match)

    return cost_matrix[1:, 1:]


@njit(cache=True, fastmath=True)
def _pad_arrs(x: np.ndarray) -> np.ndarray:
    padded_x = np.zeros((x.shape[0], x.shape[1] + 1))
    zero_arr = np.array([0.0])
    for i in range(x.shape[0]):
        padded_x[i, :] = np.concatenate((zero_arr, x[i, :]))
    return padded_x


@numba_thread_handler
def twe_pairwise_distance(
    X: np.ndarray | list[np.ndarray],
    y: np.ndarray | list[np.ndarray] | None = None,
    window: float | None = None,
    nu: float = 0.001,
    lmbda: float = 1.0,
    itakura_max_slope: float | None = None,
    n_jobs: int = 1,
) -> np.ndarray:
    """Compute the TWE pairwise distance between a set of time series.

    Parameters
    ----------
    X : np.ndarray or List of np.ndarray
        A collection of time series instances  of shape ``(n_cases, n_timepoints)``
        or ``(n_cases, n_channels, n_timepoints)``.
    y : np.ndarray or List of np.ndarray or None, default=None
        A single series or a collection of time series of shape ``(m_timepoints,)`` or
        ``(m_cases, m_timepoints)`` or ``(m_cases, m_channels, m_timepoints)``.
        If None, then the twe pairwise distance between the instances of X is
        calculated.
    window : float, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.
    nu : float, default=0.001
        A non-negative constant which characterizes the stiffness of the elastic
        twe method. Must be > 0.
    lmbda : float, default=1.0
        A constant penalty that punishes the editing efforts. Must be >= 1.0.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.
    n_jobs : int, default=1
        The number of jobs to run in parallel. If -1, then the number of jobs is set
        to the number of CPU cores. If 1, then the function is executed in a single
        thread. If greater than 1, then the function is executed in parallel.

    Returns
    -------
    np.ndarray (n_cases, n_cases)
        twe pairwise matrix between the instances of X.

    Raises
    ------
    ValueError
        If X is not 2D or 3D array when only passing X.
        If X and y are not 1D, 2D or 3D arrays when passing both X and y.
        If nu or lmbda is negative or NaN.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import twe_pairwise_distance
    >>> # Distance between each time series in a collection of time series
    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> twe_pairwise_distance(X)
    array([[ 0.   , 11.004, 14.004],
           [11.004,  0.   , 11.004],
           [14.004, 11.004,  0.   ]])

    >>> # Distance between two collections of time series
    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> y = np.array([[[11, 12, 13]],[[14, 15, 16]], [[17, 18, 19]]])
    >>> twe_pairwise_distance(X, y)
    array([[18.004, 21.004, 24.004],
           [15.004, 18.004, 21.004],
           [12.004, 15.004, 18.004]])

    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> y_univariate = np.array([11, 12, 13])
    >>> twe_pairwise_distance(X, y_univariate)
    array([[18.004],
           [15.004],
           [12.004]])

    >>> # Distance between each TS in a collection of unequal-length time series
    >>> X = [np.array([1, 2, 3]), np.array([4, 5, 6, 7]), np.array([8, 9, 10, 11, 12])]
    >>> twe_pairwise_distance(X)
    array([[ 0.   , 13.005, 19.006],
           [13.005,  0.   , 18.007],
           [19.006, 18.007,  0.   ]])
    """
    _check_non_negative(nu, "nu")
    _check_non_negative(lmbda, "lmbda")
    if window is not None or itakura_max_slope is not None:
        _warn_bounding_deprecated(stacklevel=4)

    multivariate_conversion = _is_numpy_list_multivariate(X, y)
    _check_pairwise_n_channels(X, y, multivariate_conversion)
    _X, unequal_length = _convert_collection_to_numba_list(
        X, "X", multivariate_conversion
    )
    if y is None:
        # To self
        return _twe_pairwise_distance(
            _X, window, nu, lmbda, itakura_max_slope, unequal_length
        )
    _y, y_unequal_length = _convert_collection_to_numba_list(
        y, "y", multivariate_conversion
    )
    unequal_length = unequal_length or y_unequal_length
    return _twe_from_multiple_to_multiple_distance(
        _X, _y, window, nu, lmbda, itakura_max_slope, unequal_length
    )


@njit(cache=True, fastmath=True, parallel=True)
def _twe_pairwise_distance(
    X: NumbaList[np.ndarray],
    window: float | None,
    nu: float,
    lmbda: float,
    itakura_max_slope: float | None,
    unequal_length: bool,
) -> np.ndarray:
    n_cases = len(X)
    distances = np.zeros((n_cases, n_cases))

    # Pad the arrays before so that we don't have to redo every iteration
    padded_X = NumbaList()
    for i in range(n_cases):
        padded_X.append(_pad_arrs(X[i]))

    if window is None and itakura_max_slope is None:
        for i in prange(n_cases):
            for j in range(i + 1, n_cases):
                distances[i, j] = _twe_distance_unbounded(
                    padded_X[i], padded_X[j], nu, lmbda
                )
                distances[j, i] = distances[i, j]
        return distances

    if not unequal_length:
        n_timepoints = X[0].shape[1]
        bounding_matrix = create_bounding_matrix(
            n_timepoints, n_timepoints, window, itakura_max_slope
        )

    for i in prange(n_cases):
        for j in range(i + 1, n_cases):
            x1, x2 = padded_X[i], padded_X[j]
            if unequal_length:
                bounding_matrix = create_bounding_matrix(
                    X[i].shape[1], X[j].shape[1], window, itakura_max_slope
                )
            distances[i, j] = _twe_distance(x1, x2, bounding_matrix, nu, lmbda)
            distances[j, i] = distances[i, j]

    return distances


@njit(cache=True, fastmath=True, parallel=True)
def _twe_from_multiple_to_multiple_distance(
    x: NumbaList[np.ndarray],
    y: NumbaList[np.ndarray],
    window: float | None,
    nu: float,
    lmbda: float,
    itakura_max_slope: float | None,
    unequal_length: bool,
) -> np.ndarray:
    n_cases = len(x)
    m_cases = len(y)
    distances = np.zeros((n_cases, m_cases))

    # Pad the arrays before so that we dont have to redo every iteration
    padded_x = NumbaList()
    for i in range(n_cases):
        padded_x.append(_pad_arrs(x[i]))

    padded_y = NumbaList()
    for i in range(m_cases):
        padded_y.append(_pad_arrs(y[i]))

    if window is None and itakura_max_slope is None:
        for i in prange(n_cases):
            for j in range(m_cases):
                distances[i, j] = _twe_distance_unbounded(
                    padded_x[i], padded_y[j], nu, lmbda
                )
        return distances

    if not unequal_length:
        bounding_matrix = create_bounding_matrix(
            x[0].shape[1], y[0].shape[1], window, itakura_max_slope
        )

    for i in prange(n_cases):
        for j in range(m_cases):
            x1, y1 = padded_x[i], padded_y[j]
            if unequal_length:
                bounding_matrix = create_bounding_matrix(
                    x[i].shape[1], y[j].shape[1], window, itakura_max_slope
                )
            distances[i, j] = _twe_distance(x1, y1, bounding_matrix, nu, lmbda)
    return distances


@njit(cache=True, fastmath=True)
def twe_alignment_path(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    nu: float = 0.001,
    lmbda: float = 1.0,
    itakura_max_slope: float | None = None,
) -> tuple[list[tuple[int, int]], float]:
    """Compute the TWE alignment path between two time series.

    Parameters
    ----------
    x : np.ndarray, of shape (n_channels, n_timepoints) or (n_timepoints,)
        First time series.
    y : np.ndarray, of shape (m_channels, m_timepoints) or (m_timepoints,)
        Second time series.
    window : float, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.
    nu : float, default=0.001
        A non-negative constant which characterizes the stiffness of the elastic
        twe method. Must be > 0.
    lmbda : float, default=1.0
        A constant penalty that punishes the editing efforts. Must be >= 1.0.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard TWE algorithm.

    Returns
    -------
    List[Tuple[int, int]]
        The alignment path between the two time series where each element is a tuple
        of the index in x and the index in y that have the best alignment according
        to the cost matrix.
    float
        The twe distance between the two time series.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import twe_alignment_path
    >>> x = np.array([[1, 2, 3, 6]])
    >>> y = np.array([[1, 2, 3, 4]])
    >>> twe_alignment_path(x, y)
    ([(0, 0), (1, 1), (2, 2), (3, 3)], 2.0)
    """
    cost_matrix = twe_cost_matrix(x, y, window, nu, lmbda, itakura_max_slope)
    return (
        compute_min_return_path(cost_matrix),
        cost_matrix[x.shape[-1] - 1, y.shape[-1] - 1],
    )
