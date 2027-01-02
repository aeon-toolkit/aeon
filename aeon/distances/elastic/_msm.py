"""Move-split-merge (MSM) distance between two time series."""

__maintainer__ = []


import warnings

import numpy as np
from numba import njit, objmode, prange
from numba.typed import List as NumbaList

from aeon.distances.elastic._alignment_paths import compute_min_return_path
from aeon.distances.elastic._bounding_matrix import create_bounding_matrix
from aeon.distances.elastic._validation import _check_non_negative
from aeon.distances.pointwise._squared import _univariate_squared_distance
from aeon.utils.conversion._convert_collection import _convert_collection_to_numba_list
from aeon.utils.decorators.numba_threading import numba_thread_handler
from aeon.utils.validation.collection import (
    _check_pairwise_n_channels,
    _is_numpy_list_multivariate,
)


# TODO: remove MSM bounding parameters in v1.8.0
def _warn_bounding_deprecated(stacklevel=2):
    warnings.warn(
        "The 'window' and 'itakura_max_slope' parameters are deprecated for MSM "
        "and will be removed in v1.8.0. Bounding constraints are not part of the "
        "standard MSM algorithm.",
        FutureWarning,
        stacklevel=stacklevel,
    )


@njit(cache=True, fastmath=True)
def msm_distance(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    independent: bool = True,
    c: float = 1.0,
    itakura_max_slope: float | None = None,
) -> float:
    r"""Compute the MSM distance between two time series.

    Move-Split-Merge (MSM) [1]_ is a distance method that is conceptually similar to
    other edit distance-based approaches, where similarity is calculated by using a
    set of operations to transform one series into another. Each operation has an
    associated cost, and three operations are defined for MSM: move, split, and merge.
    Move is called match in other distance function terminology and split and
    merge are equivalent to insert and delete.

    For two series, possibly of unequal length, :math:`\mathbf{x}=\{x_1,x_2,\ldots,
    x_n\}` and :math:`\mathbf{y}=\{y_1,y_2, \ldots,y_m\}` MSM works by iterating over
    series lengths :math:`i = 1 \ldots n` and :math:`j = 1 \ldote m` to find the cost
    matrix $D$ as follows.

    .. math::
        move  &= D_{i-1,j-1}+d({x_{i},y_{j}}) \\
        split &= D_{i-1,j}+cost(y_j,y_{j-1},x_i,c) \\
        merge &= D_{i,j-1}+cost(x_i,x_{i-1},y_j,c) \\
        D_{i,j} &= min(move, split, merge)

    Where :math:`D_{0,j}` and :math:`D_{i,0}` are initialised to a constant value,
    and $c$ is a parameter that represents the cost of moving off the diagonal.
    The pointwise distance function $d$ is the absolute difference rather than the
    squared distance.

    $cost$ is the cost function that calculates the cost of inserting and deleting
    values. Crucially, the cost depends on the current and adjacent values,
    rather than treating all insertions and deletions equally (for example,
    as in ERP).

    .. math::
        cost(x,y,z,c) &= c & if\;\; & y \leq x \leq z \\
                      &= c & if\;\; & y \geq x \geq z \\
                      &= c+min(|x-y|,|x-z|) & & otherwise \\

    If :math:`\mathbf{x}` and :math:`\mathbf{y$}` are multivariate, then there are two
    ways of calculating the MSM distance. The independent approach is to find the
    distance for each channel independently, then return the sum. The dependent
    approach adopts the adaptation
    described in [2]_ for computing the pointwise MSM distance over channels.
    MSM satisfies triangular inequality and is a metric.

    Parameters
    ----------
    x : np.ndarray
        First time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    y : np.ndarray
        Second time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    window : float, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.
    independent : bool, default=True
        Whether to use the independent or dependent MSM distance. The
        default is True (to use independent).
    c : float, default=1.
        Cost for split or merge operation. Default is 1. Must be non-negative.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.

    Returns
    -------
    float
        MSM distance between x and y.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    References
    ----------
    .. [1] Stefan A., Athitsos V., Das G.: The Move-Split-Merge metric for time
    series. IEEE Transactions on Knowledge and Data Engineering 25(6), 2013.

    .. [2] A. Shifaz, C. Pelletier, F. Petitjean, G. Webb: Elastic similarity and
    distance methods for multivariate time series. Knowl. Inf. Syst. 65(6), 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import msm_distance
    >>> x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    >>> y = np.array([[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]])
    >>> dist = msm_distance(x, y)
    """
    _check_non_negative(c, "c")
    if window is not None or itakura_max_slope is not None:
        with objmode():
            _warn_bounding_deprecated()

    if x.ndim == 1 and y.ndim == 1:
        _x = np.ascontiguousarray(x).reshape((1, x.shape[0]))
        _y = np.ascontiguousarray(y).reshape((1, y.shape[0]))
        if window is None and itakura_max_slope is None:
            return _msm_distance_unbounded(_x, _y, independent, c)
        bounding_matrix = create_bounding_matrix(
            _x.shape[1], _y.shape[1], window, itakura_max_slope
        )
        return _msm_distance(_x, _y, bounding_matrix, independent, c)
    if x.ndim == 2 and y.ndim == 2:
        if window is None and itakura_max_slope is None:
            return _msm_distance_unbounded(x, y, independent, c)
        bounding_matrix = create_bounding_matrix(
            x.shape[1], y.shape[1], window, itakura_max_slope
        )
        return _msm_distance(x, y, bounding_matrix, independent, c)
    raise ValueError("x and y must be 1D or 2D")


@njit(cache=True, fastmath=True)
def msm_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    independent: bool = True,
    c: float = 1.0,
    itakura_max_slope: float | None = None,
) -> np.ndarray:
    """Compute the MSM cost matrix between two time series.

    By default, this takes a collection of :math:`n` time series :math:`X` and returns a
    matrix
    :math:`D` where :math:`D_{i,j}` is the MSM distance between the :math:`i^{th}`
    and the :math:`j^{th}` series in :math:`X`. If :math:`X` is 2-dimensional,
    it is assumed to be a collection of univariate series with shape ``(n_cases,
    n_timepoints)``. If it is 3-dimensional, it is assumed to be shape ``(n_cases,
    n_channels, n_timepoints)``.

    This function has an optional argument, :math:`y`, to allow calculation of the
    distance matrix between :math:`X` and one or more series stored in :math:`y`. If
    :math:`y` is 1-dimensional, we assume it is a single univariate series and the
    distance matrix returned is shape ``(n_cases,1)``. If it is 2D, we assume it
    is a collection of univariate series with shape ``(m_cases, m_timepoints)``
    and the distance ``(n_cases,m_cases)``. If it is 3-dimensional,
    it is assumed to be shape ``(m_cases, m_channels, m_timepoints)``.


    Parameters
    ----------
    x : np.ndarray
        First time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    y : np.ndarray
        Second time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    window : float, default=None
        The window size to use for the bounding matrix. If None, the
        bounding matrix is not used.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.
    independent : bool, default=True
        Whether to use the independent or dependent MSM distance. The
        default is True (to use independent).
    c : float, default=1.
        Cost for split or merge operation. Default is 1. Must be non-negative.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.

    Returns
    -------
    np.ndarray (n_timepoints_x, n_timepoints_y)
        MSM cost matrix between x and y.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import msm_cost_matrix
    >>> x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    >>> y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    >>> msm_cost_matrix(x, y)
    array([[ 0.,  2.,  4.,  6.,  8., 10., 12., 14., 16., 18.],
           [ 2.,  0.,  2.,  4.,  6.,  8., 10., 12., 14., 16.],
           [ 4.,  2.,  0.,  2.,  4.,  6.,  8., 10., 12., 14.],
           [ 6.,  4.,  2.,  0.,  2.,  4.,  6.,  8., 10., 12.],
           [ 8.,  6.,  4.,  2.,  0.,  2.,  4.,  6.,  8., 10.],
           [10.,  8.,  6.,  4.,  2.,  0.,  2.,  4.,  6.,  8.],
           [12., 10.,  8.,  6.,  4.,  2.,  0.,  2.,  4.,  6.],
           [14., 12., 10.,  8.,  6.,  4.,  2.,  0.,  2.,  4.],
           [16., 14., 12., 10.,  8.,  6.,  4.,  2.,  0.,  2.],
           [18., 16., 14., 12., 10.,  8.,  6.,  4.,  2.,  0.]])
    """
    _check_non_negative(c, "c")
    if window is not None or itakura_max_slope is not None:
        with objmode():
            _warn_bounding_deprecated()

    if x.ndim == 1 and y.ndim == 1:
        _x = np.ascontiguousarray(x).reshape((1, x.shape[0]))
        _y = np.ascontiguousarray(y).reshape((1, y.shape[0]))
        bounding_matrix = create_bounding_matrix(
            _x.shape[1], _y.shape[1], window, itakura_max_slope
        )
        if independent:
            return _msm_independent_cost_matrix(_x, _y, bounding_matrix, c)
        return _msm_dependent_cost_matrix(_x, _y, bounding_matrix, c)
    if x.ndim == 2 and y.ndim == 2:
        bounding_matrix = create_bounding_matrix(
            x.shape[1], y.shape[1], window, itakura_max_slope
        )
        if independent:
            return _msm_independent_cost_matrix(x, y, bounding_matrix, c)
        return _msm_dependent_cost_matrix(x, y, bounding_matrix, c)
    raise ValueError("x and y must be 1D or 2D")


@njit(cache=True, fastmath=True)
def _msm_distance(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
    independent: bool,
    c: float,
) -> float:
    if independent:
        return _msm_independent_distance(x, y, bounding_matrix, c)
    return _msm_dependent_distance(x, y, bounding_matrix, c)


@njit(cache=True, fastmath=True)
def _msm_distance_unbounded(
    x: np.ndarray,
    y: np.ndarray,
    independent: bool,
    c: float,
) -> float:
    """Compute unbounded MSM without allocating or checking a bounding matrix."""
    if independent:
        return _msm_independent_distance_unbounded(x, y, c)
    return _msm_dependent_distance_unbounded(x, y, c)


@njit(cache=True, fastmath=True)
def _msm_independent_distance_unbounded(
    x: np.ndarray, y: np.ndarray, c: float
) -> float:
    """Compute independent unbounded MSM with linear auxiliary memory."""
    min_instances = min(x.shape[0], y.shape[0])
    distance = 0.0
    for i in range(min_instances):
        distance += _univariate_msm_distance_unbounded(x[i], y[i], c)
    return distance


@njit(cache=True, fastmath=True)
def _univariate_msm_distance_unbounded(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """Compute univariate unbounded MSM with two rolling rows."""
    # Iterate over the longer series so the row buffers are sized by the shorter
    # one. MSM is symmetric, so the arguments are swapped by calling the
    # implementation rather than reassigning x and y, which Numba cannot type
    # when the two series have different dtypes.
    if x.shape[0] < y.shape[0]:
        return _univariate_msm_distance_unbounded_impl(y, x, c)
    return _univariate_msm_distance_unbounded_impl(x, y, c)


@njit(cache=True, fastmath=True)
def _univariate_msm_distance_unbounded_impl(
    x: np.ndarray, y: np.ndarray, c: float
) -> float:
    x_size = x.shape[0]
    y_size = y.shape[0]

    prev = np.empty(y_size)
    curr = np.empty(y_size)

    prev[0] = np.abs(x[0] - y[0])
    for j in range(1, y_size):
        prev[j] = prev[j - 1] + _cost_independent(y[j], x[0], y[j - 1], c)

    for i in range(1, x_size):
        curr[0] = prev[0] + _cost_independent(x[i], x[i - 1], y[0], c)
        for j in range(1, y_size):
            d1 = prev[j - 1] + np.abs(x[i] - y[j])
            d2 = prev[j] + _cost_independent(x[i], x[i - 1], y[j], c)
            d3 = curr[j - 1] + _cost_independent(y[j], x[i], y[j - 1], c)
            curr[j] = min(d1, d2, d3)
        prev, curr = curr, prev

    return prev[y_size - 1]


@njit(cache=True, fastmath=True)
def _msm_dependent_distance_unbounded(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """Compute dependent unbounded MSM with two rolling rows."""
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "Dependent MSM requires x and y to have the same number of channels."
        )
    # See _univariate_msm_distance_unbounded for why this is not an in-place swap.
    if x.shape[1] < y.shape[1]:
        return _msm_dependent_distance_unbounded_impl(y, x, c)
    return _msm_dependent_distance_unbounded_impl(x, y, c)


@njit(cache=True, fastmath=True, inline="always")
def _msm_squared_point(x: np.ndarray, i: int, y: np.ndarray, j: int) -> float:
    """Squared distance between points in time-major arrays."""
    distance = 0.0
    for channel in range(x.shape[1]):
        difference = x[i, channel] - y[j, channel]
        distance += difference * difference
    return distance


@njit(cache=True, fastmath=True)
def _msm_dependent_distance_unbounded_impl(
    x: np.ndarray, y: np.ndarray, c: float
) -> float:
    # Each cell needs d1 = sq(x_i, y_j) plus the split cost
    # _cost_dependent(x_i, x_{i-1}, y_j) and the merge cost
    # _cost_dependent(y_j, x_i, y_{j-1}), where sq is the squared distance between
    # time points. Most of the sums inside those costs are already known:
    # sq(x_{i-1}, y_j) is the previous row's d1 (sprev[j]), sq(x_i, y_{j-1}) is the
    # previous column's d1 (sleft), sq(x_{i-1}, x_i) is constant along the row and
    # sq(y_{j-1}, y_j) depends only on y. Only d1 and the two midpoint distances
    # are summed per cell, in one pass over time-major (contiguous) copies.
    xt = np.ascontiguousarray(x.T)
    yt = np.ascontiguousarray(y.T)
    x_size = xt.shape[0]
    y_size = yt.shape[0]
    n_channels = xt.shape[1]

    y_steps = np.empty(y_size)
    for j in range(1, y_size):
        y_steps[j] = _msm_squared_point(yt, j - 1, yt, j)
    prev = np.empty(y_size)
    curr = np.empty(y_size)
    sprev = np.empty(y_size)
    scurr = np.empty(y_size)
    for j in range(y_size):
        sprev[j] = _msm_squared_point(xt, 0, yt, j)
    prev[0] = sprev[0]
    for j in range(1, y_size):
        prev[j] = prev[j - 1] + _cost_dependent(y[:, j], x[:, 0], y[:, j - 1], c)

    for i in range(1, x_size):
        x_step = _msm_squared_point(xt, i - 1, xt, i)
        sleft = _msm_squared_point(xt, i, yt, 0)
        scurr[0] = sleft
        left = prev[0] + _cost_dependent(x[:, i], x[:, i - 1], y[:, 0], c)
        curr[0] = left
        for j in range(1, y_size):
            distance = 0.0
            mid2 = 0.0
            mid3 = 0.0
            for channel in range(n_channels):
                xi = xt[i, channel]
                xim1 = xt[i - 1, channel]
                yj = yt[j, channel]
                yjm1 = yt[j - 1, channel]
                difference = xi - yj
                distance += difference * difference
                difference = (xim1 + yj) / 2.0 - xi
                mid2 += difference * difference
                difference = (xi + yjm1) / 2.0 - yj
                mid3 += difference * difference
            scurr[j] = distance
            # Conditional expressions, not if/else: these comparisons are data
            # dependent and compile to selects rather than mispredicted branches.
            split = c + min(x_step, distance)
            split = c if mid2 <= sprev[j] / 4.0 else split
            merge = c + min(distance, y_steps[j])
            merge = c if mid3 <= sleft / 4.0 else merge
            d1 = prev[j - 1] + distance
            d2 = prev[j] + split
            d3 = left + merge
            left = min(d1, d2, d3)
            curr[j] = left
            sleft = distance
        prev, curr = curr, prev
        sprev, scurr = scurr, sprev
    return prev[y_size - 1]


@njit(cache=True, fastmath=True)
def _msm_independent_distance(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> float:
    """Compute the independent MSM distance between two time series.

    This is optimized for memory usage by computing each channel with a two-row
    buffer (O(min(N, M)) space) and summing the per-channel distances, instead of
    allocating the full O(NM) cost matrix. The result is identical to taking the
    bottom-right cell of the summed per-channel cost matrices.
    """
    min_instances = min(x.shape[0], y.shape[0])
    distance = 0.0
    for i in range(min_instances):
        distance += _univariate_msm_distance(x[i], y[i], bounding_matrix, c)
    return distance


@njit(cache=True, fastmath=True)
def _univariate_msm_distance(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> float:
    # Iterate over the larger dimension to minimize the size of the row buffers.
    # MSM is symmetric (its cost function is symmetric in its last two arguments),
    # so swapping x and y and transposing the bounding matrix leaves the distance
    # unchanged. The swap is a call with swapped arguments rather than a
    # reassignment, which Numba cannot type when x and y have different dtypes.
    if x.shape[0] < y.shape[0]:
        return _univariate_msm_distance_impl(y, x, bounding_matrix.T, c)
    return _univariate_msm_distance_impl(x, y, bounding_matrix, c)


@njit(cache=True, fastmath=True)
def _univariate_msm_distance_impl(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> float:
    x_size = x.shape[0]
    y_size = y.shape[0]

    prev = np.full(y_size, np.inf)
    curr = np.full(y_size, np.inf)

    # First row (i == 0)
    prev[0] = np.abs(x[0] - y[0])
    for j in range(1, y_size):
        if bounding_matrix[0, j]:
            prev[j] = prev[j - 1] + _cost_independent(y[j], x[0], y[j - 1], c)

    for i in range(1, x_size):
        curr[:] = np.inf
        if bounding_matrix[i, 0]:
            curr[0] = prev[0] + _cost_independent(x[i], x[i - 1], y[0], c)
        for j in range(1, y_size):
            if bounding_matrix[i, j]:
                d1 = prev[j - 1] + np.abs(x[i] - y[j])
                d2 = prev[j] + _cost_independent(x[i], x[i - 1], y[j], c)
                d3 = curr[j - 1] + _cost_independent(y[j], x[i], y[j - 1], c)
                curr[j] = min(d1, d2, d3)
        # Ping-pong the buffers instead of copying: the row just written (curr)
        # becomes prev, and the stale buffer is recycled (re-init at loop top).
        prev, curr = curr, prev

    return prev[y_size - 1]


@njit(cache=True, fastmath=True)
def _msm_dependent_distance(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> float:
    """Compute the dependent MSM distance between two time series.

    This is optimized for memory usage by using a two-row buffer
    (O(min(N, M)) space) instead of allocating the full O(NM) cost matrix.
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "Dependent MSM requires x and y to have the same number of channels."
        )
    # Iterate over the larger dimension to minimize the size of the row buffers.
    # MSM is symmetric, so swapping x and y and transposing the bounding matrix
    # leaves the distance unchanged. The swap is a call with swapped arguments
    # rather than a reassignment, which Numba cannot type when x and y have
    # different dtypes.
    if x.shape[1] < y.shape[1]:
        return _msm_dependent_distance_impl(y, x, bounding_matrix.T, c)
    return _msm_dependent_distance_impl(x, y, bounding_matrix, c)


@njit(cache=True, fastmath=True)
def _msm_dependent_distance_impl(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> float:
    x_size = x.shape[1]
    y_size = y.shape[1]

    prev = np.full(y_size, np.inf)
    curr = np.full(y_size, np.inf)

    # First row (i == 0)
    prev[0] = _univariate_squared_distance(x[:, 0], y[:, 0])
    for j in range(1, y_size):
        if bounding_matrix[0, j]:
            prev[j] = prev[j - 1] + _cost_dependent(y[:, j], x[:, 0], y[:, j - 1], c)

    for i in range(1, x_size):
        curr[:] = np.inf
        if bounding_matrix[i, 0]:
            curr[0] = prev[0] + _cost_dependent(x[:, i], x[:, i - 1], y[:, 0], c)
        for j in range(1, y_size):
            if bounding_matrix[i, j]:
                d1 = prev[j - 1] + _univariate_squared_distance(x[:, i], y[:, j])
                d2 = prev[j] + _cost_dependent(x[:, i], x[:, i - 1], y[:, j], c)
                d3 = curr[j - 1] + _cost_dependent(y[:, j], x[:, i], y[:, j - 1], c)
                curr[j] = min(d1, d2, d3)
        # Ping-pong the buffers instead of copying: the row just written (curr)
        # becomes prev, and the stale buffer is recycled (re-init at loop top).
        prev, curr = curr, prev

    return prev[y_size - 1]


@njit(cache=True, fastmath=True)
def _msm_independent_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> np.ndarray:
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.zeros((x_size, y_size))
    min_instances = min(x.shape[0], y.shape[0])
    for i in range(min_instances):
        curr_cost_matrix = _independent_cost_matrix(x[i], y[i], bounding_matrix, c)
        cost_matrix = np.add(cost_matrix, curr_cost_matrix)
    return cost_matrix


@njit(cache=True, fastmath=True)
def _independent_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> np.ndarray:
    x_size = x.shape[0]
    y_size = y.shape[0]
    cost_matrix = np.full((x_size, y_size), np.inf)
    cost_matrix[0, 0] = np.abs(x[0] - y[0])

    for i in range(1, x_size):
        if bounding_matrix[i, 0]:
            cost = _cost_independent(x[i], x[i - 1], y[0], c)
            cost_matrix[i, 0] = cost_matrix[i - 1, 0] + cost

    for j in range(1, y_size):
        if bounding_matrix[0, j]:
            cost = _cost_independent(y[j], x[0], y[j - 1], c)
            cost_matrix[0, j] = cost_matrix[0, j - 1] + cost

    for i in range(1, x_size):
        for j in range(1, y_size):
            if bounding_matrix[i, j]:
                d1 = cost_matrix[i - 1][j - 1] + np.abs(x[i] - y[j])
                d2 = cost_matrix[i - 1, j] + _cost_independent(x[i], x[i - 1], y[j], c)
                d3 = cost_matrix[i, j - 1] + _cost_independent(y[j], x[i], y[j - 1], c)

                cost_matrix[i, j] = min(d1, d2, d3)

    return cost_matrix


@njit(cache=True, fastmath=True)
def _msm_dependent_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, c: float
) -> np.ndarray:
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "Dependent MSM requires x and y to have the same number of channels."
        )
    x_size = x.shape[1]
    y_size = y.shape[1]

    cost_matrix = np.full((x_size, y_size), np.inf)
    cost_matrix[0, 0] = _univariate_squared_distance(x[:, 0], y[:, 0])

    for i in range(1, x_size):
        if bounding_matrix[i, 0]:
            cost = _cost_dependent(x[:, i], x[:, i - 1], y[:, 0], c)
            cost_matrix[i, 0] = cost_matrix[i - 1, 0] + cost

    for j in range(1, y_size):
        if bounding_matrix[0, j]:
            cost = _cost_dependent(y[:, j], x[:, 0], y[:, j - 1], c)
            cost_matrix[0, j] = cost_matrix[0, j - 1] + cost

    for i in range(1, x_size):
        for j in range(1, y_size):
            if bounding_matrix[i, j]:
                d1 = cost_matrix[i - 1, j - 1] + _univariate_squared_distance(
                    x[:, i], y[:, j]
                )
                d2 = cost_matrix[i - 1, j] + _cost_dependent(
                    x[:, i], x[:, i - 1], y[:, j], c
                )
                d3 = cost_matrix[i, j - 1] + _cost_dependent(
                    y[:, j], x[:, i], y[:, j - 1], c
                )
                cost_matrix[i, j] = min(d1, d2, d3)

    return cost_matrix


@njit(cache=True, fastmath=True)
def _cost_dependent(x: np.ndarray, y: np.ndarray, z: np.ndarray, c: float) -> float:
    # One pass over the channels with no temporary arrays: this is called about
    # twice per cost matrix cell, so allocating a midpoint array dominated the
    # runtime. Callers must check that all series have the same number of
    # channels, as there are no bounds checks here.
    diameter = 0.0
    distance_to_mid = 0.0
    dist_to_q_prev = 0.0
    dist_to_c = 0.0
    for i in range(x.shape[0]):
        diff = y[i] - z[i]
        diameter += diff * diff
        diff = (y[i] + z[i]) / 2.0 - x[i]
        distance_to_mid += diff * diff
        diff = y[i] - x[i]
        dist_to_q_prev += diff * diff
        diff = z[i] - x[i]
        dist_to_c += diff * diff

    if distance_to_mid <= diameter / 4.0:
        return c
    return c + min(dist_to_q_prev, dist_to_c)


@njit(cache=True, fastmath=True)
def _cost_independent(x: float, y: float, z: float, c: float) -> float:
    if (y <= x <= z) or (y >= x >= z):
        return c
    return c + min(abs(x - y), abs(x - z))


@numba_thread_handler
def msm_pairwise_distance(
    X: np.ndarray | list[np.ndarray],
    y: np.ndarray | list[np.ndarray] | None = None,
    window: float | None = None,
    independent: bool = True,
    c: float = 1.0,
    itakura_max_slope: float | None = None,
    n_jobs: int = 1,
) -> np.ndarray:
    """Compute the msm pairwise distance between a set of time series.

    Parameters
    ----------
    X : np.ndarray or List of np.ndarray
        A collection of time series instances  of shape ``(n_cases, n_timepoints)``
        or ``(n_cases, n_channels, n_timepoints)``.
    y : np.ndarray or List of np.ndarray or None, default=None
        A single series or a collection of time series of shape ``(m_timepoints,)`` or
        ``(m_cases, m_timepoints)`` or ``(m_cases, m_channels, m_timepoints)``.
        If None, then the msm pairwise distance between the instances of X is
        calculated.
    window : float, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.
    independent : bool, default=True
        Whether to use the independent or dependent MSM distance. The
        default is True (to use independent).
    c : float, default=1.
        Cost for split or merge operation. Default is 1. Must be non-negative.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.
    n_jobs : int, default=1
        The number of jobs to run in parallel. If -1, then the number of jobs is set
        to the number of CPU cores. If 1, then the function is executed in a single
        thread. If greater than 1, then the function is executed in parallel.

    Returns
    -------
    np.ndarray (n_cases, n_cases)
        msm pairwise matrix between the instances of X.

    Raises
    ------
    ValueError
        If X is not 2D or 3D array when only passing X.
        If X and y are not 1D, 2D or 3D arrays when passing both X and y.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import msm_pairwise_distance
    >>> # Distance between each time series in a collection of time series
    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> msm_pairwise_distance(X)
    array([[ 0.,  8., 12.],
           [ 8.,  0.,  8.],
           [12.,  8.,  0.]])

    >>> # Distance between two collections of time series
    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> y = np.array([[[11, 12, 13]],[[14, 15, 16]], [[17, 18, 19]]])
    >>> msm_pairwise_distance(X, y)
    array([[16., 19., 22.],
           [13., 16., 19.],
           [10., 13., 16.]])

    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> y_univariate = np.array([11, 12, 13])
    >>> msm_pairwise_distance(X, y_univariate)
    array([[16.],
           [13.],
           [10.]])

    >>> # Distance between each TS in a collection of unequal-length time series
    >>> X = [np.array([1, 2, 3]), np.array([4, 5, 6, 7]), np.array([8, 9, 10, 11, 12])]
    >>> msm_pairwise_distance(X)
    array([[ 0., 10., 17.],
           [10.,  0., 14.],
           [17., 14.,  0.]])
    """
    _check_non_negative(c, "c")
    if window is not None or itakura_max_slope is not None:
        _warn_bounding_deprecated(stacklevel=4)

    multivariate_conversion = _is_numpy_list_multivariate(X, y)
    _check_pairwise_n_channels(X, y, multivariate_conversion)
    _X, unequal_length = _convert_collection_to_numba_list(
        X, "X", multivariate_conversion
    )

    if y is None:
        # To self
        return _msm_pairwise_distance(
            _X, window, independent, c, itakura_max_slope, unequal_length
        )

    _y, y_unequal_length = _convert_collection_to_numba_list(
        y, "y", multivariate_conversion
    )
    unequal_length = unequal_length or y_unequal_length
    return _msm_from_multiple_to_multiple_distance(
        _X, _y, window, independent, c, itakura_max_slope, unequal_length
    )


@njit(cache=True, fastmath=True, parallel=True)
def _msm_pairwise_distance(
    X: NumbaList[np.ndarray],
    window: float | None,
    independent: bool,
    c: float,
    itakura_max_slope: float | None,
    unequal_length: bool,
) -> np.ndarray:
    n_cases = len(X)
    distances = np.zeros((n_cases, n_cases))

    if window is None and itakura_max_slope is None:
        for i in prange(n_cases):
            for j in range(i + 1, n_cases):
                distances[i, j] = _msm_distance_unbounded(X[i], X[j], independent, c)
                distances[j, i] = distances[i, j]
        return distances

    if not unequal_length:
        n_timepoints = X[0].shape[1]
        bounding_matrix = create_bounding_matrix(
            n_timepoints, n_timepoints, window, itakura_max_slope
        )
    for i in prange(n_cases):
        for j in range(i + 1, n_cases):
            x1, x2 = X[i], X[j]
            if unequal_length:
                bounding_matrix = create_bounding_matrix(
                    x1.shape[1], x2.shape[1], window, itakura_max_slope
                )
            distances[i, j] = _msm_distance(x1, x2, bounding_matrix, independent, c)
            distances[j, i] = distances[i, j]

    return distances


@njit(cache=True, fastmath=True, parallel=True)
def _msm_from_multiple_to_multiple_distance(
    x: NumbaList[np.ndarray],
    y: NumbaList[np.ndarray],
    window: float | None,
    independent: bool,
    c: float,
    itakura_max_slope: float | None,
    unequal_length: bool,
) -> np.ndarray:
    n_cases = len(x)
    m_cases = len(y)
    distances = np.zeros((n_cases, m_cases))

    if window is None and itakura_max_slope is None:
        for i in prange(n_cases):
            for j in range(m_cases):
                distances[i, j] = _msm_distance_unbounded(x[i], y[j], independent, c)
        return distances

    if not unequal_length:
        bounding_matrix = create_bounding_matrix(
            x[0].shape[1], y[0].shape[1], window, itakura_max_slope
        )
    for i in prange(n_cases):
        for j in range(m_cases):
            x1, y1 = x[i], y[j]
            if unequal_length:
                bounding_matrix = create_bounding_matrix(
                    x1.shape[1], y1.shape[1], window, itakura_max_slope
                )
            distances[i, j] = _msm_distance(x1, y1, bounding_matrix, independent, c)
    return distances


@njit(cache=True, fastmath=True)
def msm_alignment_path(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    independent: bool = True,
    c: float = 1.0,
    itakura_max_slope: float | None = None,
) -> tuple[list[tuple[int, int]], float]:
    """Compute the msm alignment path between two time series.

    Parameters
    ----------
    x : np.ndarray
        First time series, shape ``(n_channels, n_timepoints)`` or ``(n_timepoints,)``.
    y : np.ndarray
        Second time series, shape ``(m_channels, m_timepoints)`` or ``(m_timepoints,)``.
    window : float, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.
    independent : bool, default=True
        Whether to use the independent or dependent MSM distance. The
        default is True (to use independent).
    c : float, default=1.
        Cost for split or merge operation. Default is 1. Must be non-negative.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

        Deprecated and will be removed in v1.8.0. Bounding constraints are not
        part of the standard MSM algorithm.

    Returns
    -------
    List[Tuple[int, int]]
        The alignment path between the two time series where each element is a tuple
        of the index in x and the index in y that have the best alignment according
        to the cost matrix.
    float
        The msm distance between the two time series.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import msm_alignment_path
    >>> x = np.array([[1, 2, 3, 6]])
    >>> y = np.array([[1, 2, 3, 4]])
    >>> msm_alignment_path(x, y)
    ([(0, 0), (1, 1), (2, 2), (3, 3)], 2.0)
    """
    cost_matrix = msm_cost_matrix(x, y, window, independent, c, itakura_max_slope)
    return (
        compute_min_return_path(cost_matrix),
        cost_matrix[x.shape[-1] - 1, y.shape[-1] - 1],
    )
