"""Dynamic time warping (DTW) between two time series."""

__maintainer__ = []


import numpy as np
from numba import njit, prange
from numba.typed import List as NumbaList

from aeon.distances.elastic._alignment_paths import compute_min_return_path
from aeon.distances.elastic._bounding_matrix import (
    create_band_bounds,
    create_bounding_matrix,
)
from aeon.distances.pointwise._squared import _univariate_squared_distance
from aeon.utils.conversion._convert_collection import _convert_collection_to_numba_list
from aeon.utils.decorators.numba_threading import numba_thread_handler
from aeon.utils.validation.collection import (
    _check_pairwise_n_channels,
    _is_numpy_list_multivariate,
)


@njit(cache=True, fastmath=True)
def dtw_distance(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    itakura_max_slope: float | None = None,
) -> float:
    r"""Compute the DTW distance between two time series.

    DTW is the most widely researched and used elastic distance method. It mitigates
    distortions in the time axis by realigning (warping) the series to best match
    each other. A good background into DTW can be found in [1]_. For two series,
    possibly of unequal length,
    :math:`\mathbf{x}=\{x_1,x_2,\ldots,x_n\}` and
    :math:`\mathbf{y}=\{y_1,y_2, \ldots,y_m\}` DTW first calculates
    :math:`M(\mathbf{x},\mathbf{y})`, the :math:`n \times m`
    pointwise distance matrix between series :math:`\mathbf{x}` and :math:`\mathbf{y}`,
    where :math:`M_{i,j}=   (x_i-y_j)^2`.

    A warping path

    .. math::
        P = <(e_1, f_1), (e_2, f_2), \ldots, (e_s, f_s)>

    is a set of pairs of indices that  define a traversal of matrix :math:`M`. A
    valid warping path must start at location :math:`(1,1)` and end at point :math:`(
    n,m)` and not backtrack, i.e. :math:`0 \leq e_{i+1}-e_{i} \leq 1` and :math:`0
    \leq f_{i+1}- f_i \leq 1` for all :math:`1< i < m`.

    The DTW distance between series is the path through :math:`M` that minimizes the
    total distance. The distance for any path :math:`P` of length :math:`s` is

    .. math::
        D_P(\mathbf{x},\mathbf{y}, M) =\sum_{i=1}^s M_{e_i,f_i}

    If :math:`\mathcal{P}` is the space of all possible paths, the DTW path :math:`P^*`
    is the path that has the minimum distance, hence the DTW distance between series is

    .. math::
        d_{dtw}(\mathbf{x}, \mathbf{y}) =D_{P*}(\mathbf{x},\mathbf{y}, M).

    The optimal warping path :math:`P^*` can be found exactly through a dynamic
    programming formulation. This can be a time consuming operation, and it is common to
    put a restriction on the amount of warping allowed. This is implemented through
    per-row band bounds that restrict which cells of :math:`M` the dynamic program
    visits, so a narrower band reduces both computation and memory.
    The most common bounding strategies include the Sakoe-Chiba band [2]_. The width
    of the allowed warping is controlled through the ``window`` parameter
    which sets the maximum proportion of warping allowed.

    Parameters
    ----------
    x : np.ndarray
        First time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    y : np.ndarray
        Second time series, either univariate, shape ``(n_timepoints,)``, or
        multivariate, shape ``(n_channels, n_timepoints)``.
    window : float or None, default=None
        The window to use for the bounding matrix. If ``window=None`` and
        ``itakura_max_slope=None``, no bounding is used.
        Window is a percentage deviation from the diagonal of the DTW cost matrix, so if
        ``window = 0.1`` then 10% of the series length is the maximum warping allowed.
        This parameter limits how far DTW is allowed to warp in time by restricting
        alignments to a diagonal band whose half-width is ``int(window * n)`` cells,
        where ``n`` is the length of the shorter series. For unequal-length series the
        band follows the interpolated diagonal of the cost matrix.
        For example, if both series have 10 time points and ``window = 0.1``, the
        warping path may deviate by at most one cell from the diagonal.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

    Returns
    -------
    float
        DTW distance between x and y, minimum value 0.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    References
    ----------
    .. [1] Ratanamahatana C and Keogh E.: Three myths about dynamic time warping data
    mining, Proceedings of 5th SIAM International Conference on Data Mining, 2005.

    .. [2] Sakoe H. and Chiba S.: Dynamic programming algorithm optimization for
    spoken word recognition. IEEE Transactions on Acoustics, Speech, and Signal
    Processing 26(1):43–49, 1978.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import dtw_distance
    >>> x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> y = np.array([11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
    >>> dtw_distance(x, y) # 1D series
    768.0
    >>> x = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [0, 1, 0, 2, 0]])
    >>> y = np.array([[11, 12, 13, 14],[7, 8, 9, 20],[1, 3, 4, 5]] )
    >>> dtw_distance(x, y) # 2D series with 3 channels, unequal length
    564.0
    """
    if x.ndim == 1 and y.ndim == 1:
        _x = np.ascontiguousarray(x).reshape((1, x.shape[0]))
        _y = np.ascontiguousarray(y).reshape((1, y.shape[0]))
        return _dtw_distance_direct(_x, _y, window, itakura_max_slope)
    if x.ndim == 2 and y.ndim == 2:
        return _dtw_distance_direct(x, y, window, itakura_max_slope)
    raise ValueError("x and y must be 1D or 2D")


@njit(cache=True, fastmath=True)
def dtw_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    itakura_max_slope: float | None = None,
) -> np.ndarray:
    r"""Compute the DTW accumulated cost matrix between two time series.

    Entry :math:`(i,j)` of the returned matrix is the cost of the optimal warping
    path aligning the first :math:`i+1` points of ``x`` with the first :math:`j+1`
    points of ``y``, where the pointwise cost is the squared distance
    :math:`(x_i-y_j)^2`. It is used in the DTW path calculations.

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
        is used. window is a percentage deviation, so if ``window = 0.1``,
        10% of the series length is the max warping allowed.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

    Returns
    -------
    np.ndarray (n_timepoints, m_timepoints)
        dtw cost matrix between x and y.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import dtw_cost_matrix
    >>> x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    >>> y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    >>> dtw_cost_matrix(x, y)
    array([[  0.,   1.,   5.,  14.,  30.,  55.,  91., 140., 204., 285.],
           [  1.,   0.,   1.,   5.,  14.,  30.,  55.,  91., 140., 204.],
           [  5.,   1.,   0.,   1.,   5.,  14.,  30.,  55.,  91., 140.],
           [ 14.,   5.,   1.,   0.,   1.,   5.,  14.,  30.,  55.,  91.],
           [ 30.,  14.,   5.,   1.,   0.,   1.,   5.,  14.,  30.,  55.],
           [ 55.,  30.,  14.,   5.,   1.,   0.,   1.,   5.,  14.,  30.],
           [ 91.,  55.,  30.,  14.,   5.,   1.,   0.,   1.,   5.,  14.],
           [140.,  91.,  55.,  30.,  14.,   5.,   1.,   0.,   1.,   5.],
           [204., 140.,  91.,  55.,  30.,  14.,   5.,   1.,   0.,   1.],
           [285., 204., 140.,  91.,  55.,  30.,  14.,   5.,   1.,   0.]])
    """
    if x.ndim == 1 and y.ndim == 1:
        _x = np.ascontiguousarray(x).reshape((1, x.shape[0]))
        _y = np.ascontiguousarray(y).reshape((1, y.shape[0]))
        bounding_matrix = create_bounding_matrix(
            _x.shape[1], _y.shape[1], window, itakura_max_slope
        )
        return _dtw_cost_matrix(_x, _y, bounding_matrix)
    if x.ndim == 2 and y.ndim == 2:
        bounding_matrix = create_bounding_matrix(
            x.shape[1], y.shape[1], window, itakura_max_slope
        )
        return _dtw_cost_matrix(x, y, bounding_matrix)
    raise ValueError("x and y must be 1D or 2D")


@njit(cache=True, fastmath=True)
def _dtw_distance(x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray) -> float:
    """Compute the DTW distance between two time series.

    This function is optimized for memory usage by using a two-row buffer
    (O(min(N, M)) space complexity) instead of allocating the full cost matrix (O(NM)).
    """
    # Optimization: Ensure we iterate over the larger dimension to minimize the
    # size of the cost vectors (prev and curr), which are allocated based on y.
    # If x is smaller than y, we call the implementation with swapped arguments
    # to avoid in-place variable mutation and Numba type unification failures.
    if x.shape[1] < y.shape[1]:
        return _dtw_distance_impl(y, x, bounding_matrix.T)
    return _dtw_distance_impl(x, y, bounding_matrix)


@njit(cache=True, fastmath=True)
def _dtw_distance_impl(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray
) -> float:
    x_size = x.shape[1]
    y_size = y.shape[1]

    # prev represents the previous row (i-1), curr represents the current row (i)
    # The size is y_size + 1 to handle the boundary condition at index 0
    prev = np.full(y_size + 1, np.inf)
    curr = np.full(y_size + 1, np.inf)

    # Initial condition: distance at (0, 0) is 0
    prev[0] = 0.0

    for i in range(x_size):
        # Boundary condition: The cell to the left of the first column is infinity
        curr[0] = np.inf

        for j in range(y_size):
            if bounding_matrix[i, j]:
                cost = _univariate_squared_distance(x[:, i], y[:, j])

                # DTW recurrence:
                # prev[j]   corresponds to matrix[i, j]     (Diagonal)
                # prev[j+1] corresponds to matrix[i, j+1]   (Top)
                # curr[j]   corresponds to matrix[i+1, j]   (Left)
                min_cost = min(
                    prev[j],  # Diagonal
                    prev[j + 1],  # Top
                    curr[j],  # Left
                )

                curr[j + 1] = cost + min_cost
            else:
                curr[j + 1] = np.inf

        # Move current row to previous row for the next iteration
        prev[:] = curr[:]

    return prev[y_size]


@njit(cache=True, fastmath=True)
def _dtw_distance_direct(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None,
    itakura_max_slope: float | None,
) -> float:
    """DTW distance without materializing a dense bounding matrix.

    Computes per-row band bounds directly (O(n) memory instead of O(n*m)) and
    runs a banded DP that only visits in-band cells, so a Sakoe-Chiba window or
    Itakura parallelogram reduces work proportionally instead of just masking.
    """
    # Iterate over the larger dimension so the rolling buffers are sized by the
    # smaller one (same optimization as _dtw_distance). Bounds are computed after
    # the swap, which matches the dense version's transposed construction.
    # Note: For unequal-length series with Itakura parallelogram, the constraint
    # is asymmetric under transposition, so the swap is skipped to maintain
    # exact alignment with create_bounding_matrix.
    if itakura_max_slope is None and x.shape[1] < y.shape[1]:
        return _dtw_distance_direct_impl(y, x, window, itakura_max_slope)
    return _dtw_distance_direct_impl(x, y, window, itakura_max_slope)


@njit(cache=True, fastmath=True)
def _dtw_distance_direct_impl(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None,
    itakura_max_slope: float | None,
) -> float:
    x_size = x.shape[1]
    y_size = y.shape[1]
    if itakura_max_slope is None and x_size == y_size:
        # Equal-length Sakoe-Chiba rows have closed-form bounds
        # [max(0, i - t), min(n, i + t + 1)) with t = int(window * n) -- identical
        # to create_bounding_matrix's stepping construction in this case -- so no
        # bounds arrays are needed at all: the only O(n) memory is the two rolling
        # cost rows, matching dtaidistance's compact storage.
        if window is None or window == 1.0:
            thickness = y_size  # covers the whole matrix: full window
        else:
            if window < 0 or window > 1:
                raise ValueError("window must be between 0 and 1")
            thickness = int(window * y_size)
        return _dtw_distance_sakoe_equal(x, y, thickness)
    j_start, j_end = create_band_bounds(x_size, y_size, window, itakura_max_slope)
    return _dtw_distance_banded(x, y, j_start, j_end)


@njit(cache=True, fastmath=True)
def _dtw_distance_sakoe_equal(x: np.ndarray, y: np.ndarray, thickness: int) -> float:
    """Banded DTW for equal-length series with inline Sakoe-Chiba row bounds.

    Same recurrence and buffer discipline as _dtw_distance_banded, but the band
    [max(0, i - thickness), min(n, i + thickness + 1)) is computed per row instead
    of stored, eliminating the bounds arrays.
    """
    n = x.shape[1]
    prev = np.full(n + 1, np.inf)
    curr = np.full(n + 1, np.inf)
    prev[0] = 0.0

    # Univariate fast path: read scalars from flat 1D views instead of creating two
    # strided column views and running the channel loop for every DP cell.
    univariate = x.shape[0] == 1 and y.shape[0] == 1
    x0 = x[0]
    y0 = y[0]

    for i in range(n):
        start = i - thickness
        if start < 0:
            start = 0
        end = i + thickness + 1
        if end > n:
            end = n
        curr[start] = np.inf

        if univariate:
            xi = x0[i]
            for j in range(start, end):
                difference = xi - y0[j]
                curr[j + 1] = difference * difference + min(
                    prev[j], prev[j + 1], curr[j]
                )
        else:
            for j in range(start, end):
                cost = _univariate_squared_distance(x[:, i], y[:, j])
                curr[j + 1] = cost + min(prev[j], prev[j + 1], curr[j])

        prev, curr = curr, prev

    return prev[n]


@njit(cache=True, fastmath=True)
def _dtw_distance_banded(
    x: np.ndarray, y: np.ndarray, j_start: np.ndarray, j_end: np.ndarray
) -> float:
    """Banded DTW on per-row column bounds [j_start[i], j_end[i]).

    Uses a two-buffer scheme sized by the second input's length (O(min(N, M))
    when inputs are swapped, or O(M) for unswapped Itakura constraints where y
    can be the longer series). The inner loop covers only the in-band range,
    and the row hand-off is a buffer swap instead of an O(M) copy.

    Correctness of buffer reuse relies on j_start and j_end being non-decreasing
    (guaranteed by create_band_bounds): positions right of a row's band still
    hold +inf from initialization (no earlier row's band reached them), and the
    single readable position left of the band is explicitly set to +inf each row.
    """
    x_size = x.shape[1]
    y_size = y.shape[1]

    # A row with an empty band (possible for extreme Itakura slopes) means no
    # valid warping path exists; the dense-masked DP yields +inf there too.
    for i in range(x_size):
        if j_end[i] <= j_start[i]:
            return np.inf

    prev = np.full(y_size + 1, np.inf)
    curr = np.full(y_size + 1, np.inf)
    prev[0] = 0.0

    # Univariate fast path: read scalars from flat 1D views instead of creating two
    # strided column views and running the channel loop for every DP cell.
    univariate = x.shape[0] == 1 and y.shape[0] == 1
    x0 = x[0]
    y0 = y[0]

    for i in range(x_size):
        start = j_start[i]
        end = j_end[i]
        # curr[start] stores cell (i, start - 1), which is out of band (or the
        # column-0 boundary when start == 0): always +inf.
        curr[start] = np.inf

        if univariate:
            xi = x0[i]
            for j in range(start, end):
                difference = xi - y0[j]
                curr[j + 1] = difference * difference + min(
                    prev[j], prev[j + 1], curr[j]
                )
        else:
            for j in range(start, end):
                cost = _univariate_squared_distance(x[:, i], y[:, j])
                curr[j + 1] = cost + min(prev[j], prev[j + 1], curr[j])

        prev, curr = curr, prev

    return prev[y_size]


@njit(cache=True, fastmath=True)
def _dtw_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray
) -> np.ndarray:
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.full((x_size + 1, y_size + 1), np.inf)
    cost_matrix[0, 0] = 0.0

    for i in range(x_size):
        for j in range(y_size):
            if bounding_matrix[i, j]:
                cost_matrix[i + 1, j + 1] = _univariate_squared_distance(
                    x[:, i], y[:, j]
                ) + min(
                    cost_matrix[i, j + 1],
                    cost_matrix[i + 1, j],
                    cost_matrix[i, j],
                )

    return cost_matrix[1:, 1:]


def _check_dtw_parameters(x_list, window, itakura_max_slope, y_list=None):
    """Raise the errors dtw_distance raises for these parameters.

    Numba does not propagate exceptions raised inside a prange body, so the checks
    run here, before the parallel kernels. The Itakura bounds divide by the length of
    the first series of a pair minus one and minus two, so the series in X need at
    least 3 time points. The slope check depends on the shorter series of each pair,
    so it uses the shortest series across X and y.
    """
    min_x_length = min((s.shape[1] for s in x_list), default=None)
    min_length = min_x_length
    if y_list is not None:
        min_y_length = min((s.shape[1] for s in y_list), default=None)
        if min_length is None or (
            min_y_length is not None and min_y_length < min_length
        ):
            min_length = min_y_length
    if itakura_max_slope is not None:
        if itakura_max_slope < 0 or itakura_max_slope > 1:
            raise ValueError("itakura_max_slope must be between 0 and 1")
        if min_x_length is None or min_length is None:
            return
        if min_x_length < 3:
            raise ZeroDivisionError(
                "itakura_max_slope requires the series in X to have at least 3 "
                "time points"
            )
        if np.floor((itakura_max_slope * (min_length / 100)) * 100) == 0:
            raise ZeroDivisionError(
                "itakura_max_slope is too small for the series length: "
                "floor(itakura_max_slope * min(n, m)) must be at least 1"
            )
    elif window is not None and window != 1.0:
        if window < 0 or window > 1:
            raise ValueError("window must be between 0 and 1")


@numba_thread_handler
def dtw_pairwise_distance(
    X: np.ndarray | list[np.ndarray],
    y: np.ndarray | list[np.ndarray] | None = None,
    window: float | None = None,
    itakura_max_slope: float | None = None,
    n_jobs: int = 1,
) -> np.ndarray:
    r"""Compute the DTW pairwise distance between a set of time series.

    By default, this takes a collection of :math:`n` time series :math:`X` and returns a
    matrix
    :math:`D` where :math:`D_{i,j}` is the DTW distance between the :math:`i^{th}`
    and the :math:`j^{th}` series in :math:`X`. If :math:`X` is 2 dimensional,
    it is assumed to be a collection of univariate series with shape ``(n_cases,
    n_timepoints)``. If it is 3 dimensional, it is assumed to be shape ``(n_cases,
    n_channels, n_timepoints)``.

    This function has an optional argument, :math:`y`, to allow calculation of the
    distance matrix between :math:`X` and one or more series stored in :math:`y`. If
    :math:`y` is 1 dimensional, we assume it is a single univariate series and the
    distance matrix returned is shape ``(n_cases,1)``. If it is 2D, we assume it
    is a collection of univariate series with shape ``(m_cases, m_timepoints)``
    and the distance ``(n_cases,m_cases)``. If it is 3 dimensional,
    it is assumed to be shape ``(m_cases, m_channels, m_timepoints)``.

    Parameters
    ----------
    X : np.ndarray or List of np.ndarray
        A collection of time series instances  of shape ``(n_cases, n_timepoints)``
        or ``(n_cases, n_channels, n_timepoints)``.
    y : np.ndarray or List of np.ndarray or None, default=None
        A single series or a collection of time series of shape ``(m_timepoints,)`` or
        ``(m_cases, m_timepoints)`` or ``(m_cases, m_channels, m_timepoints)``.
        If None, then the dtw pairwise distance between the instances of X is
        calculated.
    window : float or None, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.
    n_jobs : int, default=1
        The number of jobs to run in parallel. If -1, then the number of jobs is set
        to the number of CPU cores. If 1, then the function is executed in a single
        thread. If greater than 1, then the function is executed in parallel.

    Returns
    -------
    np.ndarray
        DTW pairwise matrix between the instances of X of shape
        ``(n_cases, n_cases)`` or between X and y of shape ``(n_cases,
        m_cases)``.

    Raises
    ------
    ValueError
        If X is not 2D or 3D array and if y is not 1D, 2D or 3D arrays when passing y.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import dtw_pairwise_distance
    >>> # Distance between each time series in a collection of time series
    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> dtw_pairwise_distance(X)
    array([[  0.,  26., 108.],
           [ 26.,   0.,  26.],
           [108.,  26.,   0.]])

    >>> # Distance between two collections of time series
    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> y = np.array([[[11, 12, 13]],[[14, 15, 16]], [[17, 18, 19]]])
    >>> dtw_pairwise_distance(X, y)
    array([[300., 507., 768.],
           [147., 300., 507.],
           [ 48., 147., 300.]])

    >>> X = np.array([[[1, 2, 3]],[[4, 5, 6]], [[7, 8, 9]]])
    >>> y_univariate = np.array([11, 12, 13])
    >>> dtw_pairwise_distance(X, y_univariate)
    array([[300.],
           [147.],
           [ 48.]])

    >>> # Distance between each TS in a collection of unequal-length time series
    >>> X = [np.array([1, 2, 3]), np.array([4, 5, 6, 7]), np.array([8, 9, 10, 11, 12])]
    >>> dtw_pairwise_distance(X)
    array([[  0.,  42., 292.],
           [ 42.,   0.,  83.],
           [292.,  83.,   0.]])
    """
    multivariate_conversion = _is_numpy_list_multivariate(X, y)
    _check_pairwise_n_channels(X, y, multivariate_conversion)
    _X, _ = _convert_collection_to_numba_list(X, "X", multivariate_conversion)

    if y is None:
        # To self
        _check_dtw_parameters(_X, window, itakura_max_slope)
        return _dtw_pairwise_distance(_X, window, itakura_max_slope)
    _y, _ = _convert_collection_to_numba_list(y, "y", multivariate_conversion)
    _check_dtw_parameters(_X, window, itakura_max_slope, _y)
    return _dtw_from_multiple_to_multiple_distance(_X, _y, window, itakura_max_slope)


@njit(cache=True, fastmath=True, parallel=True)
def _dtw_pairwise_distance(
    X: NumbaList[np.ndarray],
    window: float | None,
    itakura_max_slope: float | None,
) -> np.ndarray:
    n_cases = len(X)
    distances = np.zeros((n_cases, n_cases))

    # _dtw_distance_direct computes band bounds per pair: closed-form (zero setup)
    # for equal-length pairs, O(n) bounds arrays otherwise -- so nothing needs to
    # be hoisted here and no dense mask is ever built.
    for i in prange(n_cases):
        for j in range(i + 1, n_cases):
            distances[i, j] = _dtw_distance_direct(
                X[i], X[j], window, itakura_max_slope
            )
            distances[j, i] = distances[i, j]

    return distances


@njit(cache=True, fastmath=True, parallel=True)
def _dtw_from_multiple_to_multiple_distance(
    x: NumbaList[np.ndarray],
    y: NumbaList[np.ndarray],
    window: float | None,
    itakura_max_slope: float | None,
) -> np.ndarray:
    n_cases = len(x)
    m_cases = len(y)
    distances = np.zeros((n_cases, m_cases))

    # See _dtw_pairwise_distance: per-pair band bounds replace the dense mask.
    for i in prange(n_cases):
        for j in range(m_cases):
            distances[i, j] = _dtw_distance_direct(
                x[i], y[j], window, itakura_max_slope
            )
    return distances


@njit(cache=True, fastmath=True)
def dtw_alignment_path(
    x: np.ndarray,
    y: np.ndarray,
    window: float | None = None,
    itakura_max_slope: float | None = None,
) -> tuple[list[tuple[int, int]], float]:
    """Compute the DTW alignment path between two time series.

    Parameters
    ----------
    x : np.ndarray
        First time series, shape ``(n_channels, n_timepoints)`` or ``(n_timepoints,)``.
    y : np.ndarray
        Second time series, shape ``(m_channels, m_timepoints)`` or ``(m_timepoints,)``.
    window : float, default=None
        The window to use for the bounding matrix. If None, no bounding matrix
        is used.
    itakura_max_slope : float, default=None
        Maximum slope as a proportion of the number of time points used to create
        Itakura parallelogram on the bounding matrix. Must be between 0. and 1.

    Returns
    -------
    List[Tuple[int, int]]
        The alignment path between the two time series where each element is a tuple
        of the index in x and the index in y that have the best alignment according
        to the cost matrix.
    float
        The DTW distance between the two time series.

    Raises
    ------
    ValueError
        If x and y are not 1D or 2D arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import dtw_alignment_path
    >>> x = np.array([[1, 2, 3, 6]])
    >>> y = np.array([[1, 2, 3, 4]])
    >>> dtw_alignment_path(x, y)
    ([(0, 0), (1, 1), (2, 2), (3, 3)], 4.0)
    """
    cost_matrix = dtw_cost_matrix(x, y, window, itakura_max_slope)
    return (
        compute_min_return_path(cost_matrix),
        cost_matrix[x.shape[-1] - 1, y.shape[-1] - 1],
    )
