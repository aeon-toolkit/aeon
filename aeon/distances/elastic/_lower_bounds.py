"""Lower-bound functions for Dynamic Time Warping (DTW)."""

__maintainer__ = []
__all__ = ["dtw_envelope", "lb_keogh"]

import math

import numpy as np
from numba import njit

from aeon.distances.elastic._bounding_matrix import create_band_bounds


def _validate_band_params(
    x_size: int,
    y_size: int,
    window: float | None,
    itakura_max_slope: float | None,
) -> None:
    """Validate series lengths and DTW band parameters."""
    if x_size < 1 or y_size < 1:
        raise ValueError("Input series must be non-empty.")

    if window is not None:
        if isinstance(window, bool) or np.isnan(window) or window < 0.0 or window > 1.0:
            raise ValueError("window must be between 0 and 1.")

    if itakura_max_slope is not None:
        if (
            isinstance(itakura_max_slope, bool)
            or np.isnan(itakura_max_slope)
            or itakura_max_slope <= 0.0
            or itakura_max_slope > 1.0
        ):
            raise ValueError("itakura_max_slope must be in (0, 1].")
        if x_size < 3 or y_size < 3:
            raise ValueError("itakura_max_slope requires series of length at least 3.")
        # Guard against floor(max_slope_percent * min(n, m)) == 0 in _itakura_bounds.
        one_percent = min(x_size, y_size) / 100.0
        if math.floor((itakura_max_slope * one_percent) * 100.0) < 1:
            raise ValueError(
                "itakura_max_slope is too small for the given series lengths."
            )


def _as_float_2d(arr: np.ndarray, name: str) -> tuple[np.ndarray, bool]:
    """Validate a 1D or 2D series and return a contiguous 2D float view/copy."""
    arr = np.asarray(arr)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be a 1D or 2D array, got {arr.ndim}D.")
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float64, copy=False)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = np.ascontiguousarray(arr).reshape((1, arr.shape[0]))
    else:
        arr = np.ascontiguousarray(arr)
    return arr, is_1d


@njit(cache=True)
def _compute_envelope_2d(
    y: np.ndarray,
    j_start: np.ndarray,
    j_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row upper and lower envelopes in O(n + m) per channel.

    Uses monotonic deques over the non-decreasing half-open band intervals
    ``[j_start[i], j_end[i])`` returned by :func:`create_band_bounds`.
    """
    n_channels = y.shape[0]
    y_size = y.shape[1]
    x_size = j_start.shape[0]

    upper = np.empty((n_channels, x_size), dtype=y.dtype)
    lower = np.empty((n_channels, x_size), dtype=y.dtype)

    dq_max = np.empty(y_size, dtype=np.int64)
    dq_min = np.empty(y_size, dtype=np.int64)

    for c in range(n_channels):
        yc = y[c]
        max_head = 0
        max_tail = 0
        min_head = 0
        min_tail = 0
        pushed = 0

        for i in range(x_size):
            start = j_start[i]
            end = j_end[i]
            if end > y_size:
                end = y_size
            if start < 0:
                start = 0

            if start >= end:
                # Empty band row: no alignment cell exists, so keep contribution 0.
                upper[c, i] = np.inf
                lower[c, i] = -np.inf
                continue

            while pushed < end:
                val = yc[pushed]
                while max_tail > max_head and yc[dq_max[max_tail - 1]] <= val:
                    max_tail -= 1
                dq_max[max_tail] = pushed
                max_tail += 1

                while min_tail > min_head and yc[dq_min[min_tail - 1]] >= val:
                    min_tail -= 1
                dq_min[min_tail] = pushed
                min_tail += 1

                pushed += 1

            while max_head < max_tail and dq_max[max_head] < start:
                max_head += 1
            while min_head < min_tail and dq_min[min_head] < start:
                min_head += 1

            upper[c, i] = yc[dq_max[max_head]]
            lower[c, i] = yc[dq_min[min_head]]

    return upper, lower


@njit(cache=True)
def _lb_keogh_from_envelope_2d(
    x: np.ndarray,
    upper: np.ndarray,
    lower: np.ndarray,
    best_so_far: float,
) -> float:
    """Compute squared-Euclidean LB_Keogh from a precomputed envelope."""
    n_channels = x.shape[0]
    x_size = x.shape[1]
    total = 0.0

    for i in range(x_size):
        point_cost = 0.0
        for c in range(n_channels):
            xi = x[c, i]
            ui = upper[c, i]
            li = lower[c, i]
            if xi > ui:
                diff = xi - ui
                point_cost += diff * diff
            elif xi < li:
                diff = li - xi
                point_cost += diff * diff
        total += point_cost
        if total > best_so_far:
            return total

    return total


def dtw_envelope(
    y: np.ndarray,
    window: float | None = None,
    itakura_max_slope: float | None = None,
    query_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the upper and lower DTW warping envelope for a time series.

    For each position ``i`` and channel ``c``, the envelope stores the maximum
    and minimum of ``y[c, j]`` over all indices ``j`` allowed by
    :func:`aeon.distances.elastic._bounding_matrix.create_band_bounds` for
    row ``i``. Precomputing the envelope lets :func:`lb_keogh` evaluate many
    series ``x`` of length ``query_length`` against ``y`` without rebuilding
    it, bounding ``dtw_distance(x, y)`` in that order.

    Inputs must contain finite real values; integer arrays are converted to
    ``float64``.

    Parameters
    ----------
    y : np.ndarray
        Series to envelope, either univariate of shape ``(n_timepoints,)`` or
        multivariate of shape ``(n_channels, n_timepoints)``.
    window : float or None, default=None
        Sakoe-Chiba window size as a proportion in ``[0, 1]`` of the shorter
        series length. If ``window=None`` and ``itakura_max_slope=None``, the
        envelope spans the entire series ``y``.
    itakura_max_slope : float or None, default=None
        Maximum slope for an Itakura parallelogram in ``(0, 1]``. Requires
        both series to have length at least 3. Takes precedence if both
        ``window`` and ``itakura_max_slope`` are given, matching
        :func:`aeon.distances.dtw_distance`.
    query_length : int or None, default=None
        Length of the series ``x`` that will be compared against ``y``. If
        ``None``, defaults to the length of ``y``.

    Returns
    -------
    upper : np.ndarray
        Upper envelope of shape ``(query_length,)`` for 1D input or
        ``(n_channels, query_length)`` for 2D input.
    lower : np.ndarray
        Lower envelope matching the shape and dtype of ``upper``.

    Raises
    ------
    ValueError
        If ``y`` is not 1D or 2D, is empty, or if ``query_length`` or the band
        parameters are invalid.

    References
    ----------
    .. [1] E. Keogh and C. A. Ratanamahatana, "Exact indexing of dynamic time
       warping," Knowledge and Information Systems, 7(3):358-386, 2005.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import dtw_envelope
    >>> y = np.array([2.0, 2.0, 6.0, 1.0, 3.0])
    >>> upper, lower = dtw_envelope(y, window=0.2)
    >>> upper
    array([2., 6., 6., 6., 3.])
    >>> lower
    array([2., 2., 1., 1., 1.])
    """
    y_2d, is_1d = _as_float_2d(y, "y")
    y_size = y_2d.shape[1]
    if query_length is None:
        x_size = y_size
    elif (
        isinstance(query_length, bool)
        or not isinstance(query_length, (int, np.integer))
        or query_length < 1
    ):
        raise ValueError("query_length must be a positive integer.")
    else:
        x_size = int(query_length)

    _validate_band_params(x_size, y_size, window, itakura_max_slope)
    j_start, j_end = create_band_bounds(x_size, y_size, window, itakura_max_slope)
    upper, lower = _compute_envelope_2d(y_2d, j_start, j_end)

    if is_1d:
        return upper[0], lower[0]
    return upper, lower


def lb_keogh(
    x: np.ndarray,
    y: np.ndarray | None = None,
    window: float | None = None,
    itakura_max_slope: float | None = None,
    envelope: tuple[np.ndarray, np.ndarray] | None = None,
    best_so_far: float = np.inf,
) -> float:
    r"""Compute the LB_Keogh lower bound for squared-Euclidean DTW distance.

    LB_Keogh [1]_ computes the sum of squared distances between points of ``x``
    that fall outside the warping envelope ``(upper, lower)`` of ``y``:

    .. math::
        \mathrm{LB\_Keogh}(x, y) = \sum_{i=0}^{n-1} \sum_{c=0}^{C-1}
        \begin{cases}
            (x_{c,i} - U_{c,i})^2 & \text{if } x_{c,i} > U_{c,i} \\
            (L_{c,i} - x_{c,i})^2 & \text{if } x_{c,i} < L_{c,i} \\
            0 & \text{otherwise}
        \end{cases}

    Because the envelope is built using
    :func:`aeon.distances.elastic._bounding_matrix.create_band_bounds`, the
    returned value is guaranteed to be less than or equal to
    ``dtw_distance(x, y, window=window, itakura_max_slope=itakura_max_slope)``
    in that argument order (up to floating-point rounding). ``y`` is always
    the enveloped series, so ``lb_keogh(x, envelope=dtw_envelope(y, ...))``
    bounds ``dtw_distance(x, y)``; for asymmetric unequal-length Itakura
    bounds it can exceed ``dtw_distance(y, x)``.

    Inputs must contain finite real values; integer arrays are converted to
    ``float64``.

    Note that LB_Keogh is not symmetric: ``lb_keogh(x, y)`` may differ from
    ``lb_keogh(y, x)``.

    Parameters
    ----------
    x : np.ndarray
        Non-enveloped time series, either univariate of shape
        ``(n_timepoints,)`` or multivariate of shape
        ``(n_channels, n_timepoints)``.
    y : np.ndarray or None, default=None
        Enveloped time series with the same number of dimensions (and channels,
        for 2D input) as ``x``. Required when ``envelope`` is ``None``; must be
        ``None`` when ``envelope`` is provided.
    window : float or None, default=None
        Sakoe-Chiba window size as a proportion in ``[0, 1]`` of the shorter
        series length. Must be ``None`` when ``envelope`` is provided.
    itakura_max_slope : float or None, default=None
        Maximum slope for an Itakura parallelogram in ``(0, 1]``. Must be
        ``None`` when ``envelope`` is provided. Takes precedence if both
        ``window`` and ``itakura_max_slope`` are given, matching
        :func:`aeon.distances.dtw_distance`.
    envelope : tuple of (np.ndarray, np.ndarray) or None, default=None
        Precomputed ``(upper, lower)`` envelope returned by
        :func:`dtw_envelope`. Cannot be combined with ``y``, ``window``, or
        ``itakura_max_slope``.
    best_so_far : float, default=np.inf
        Early-abandoning threshold. As soon as the accumulated lower bound
        exceeds ``best_so_far``, the partial sum (which is still a valid lower
        bound and strictly greater than ``best_so_far``) is returned.

    Returns
    -------
    float
        Lower bound on ``dtw_distance(x, y, window=window,
        itakura_max_slope=itakura_max_slope)``.

    Raises
    ------
    ValueError
        If both ``y`` and ``envelope`` are ``None``, if ``envelope`` is passed
        together with ``y``, ``window``, or ``itakura_max_slope``, if array
        dimensions or channel counts do not match, if ``envelope`` has invalid
        shape or inverted bounds (``lower > upper``), or if the band
        parameters are invalid.

    References
    ----------
    .. [1] E. Keogh and C. A. Ratanamahatana, "Exact indexing of dynamic time
       warping," Knowledge and Information Systems, 7(3):358-386, 2005.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.distances import dtw_distance, dtw_envelope, lb_keogh
    >>> x = np.array([1.0, 5.0, 2.0, 3.0, 2.0])
    >>> y = np.array([2.0, 2.0, 6.0, 1.0, 3.0])
    >>> lb_keogh(x, y, window=0.2)
    1.0
    >>> dtw_distance(x, y, window=0.2)
    5.0
    >>> env = dtw_envelope(y, window=0.2)
    >>> lb_keogh(x, envelope=env)
    1.0
    >>> # 1-NN search: envelope the query once and bound dtw_distance(c, query).
    >>> query = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    >>> candidates = [np.array([0.5, 0.5, 0.5, 0.5, 0.5]), np.full(5, 5.0)]
    >>> q_env = dtw_envelope(query, window=0.2)
    >>> best_idx, best_dist = -1, np.inf
    >>> for idx, cand in enumerate(candidates):
    ...     if lb_keogh(cand, envelope=q_env, best_so_far=best_dist) > best_dist:
    ...         continue
    ...     dist = dtw_distance(cand, query, window=0.2)
    ...     if dist < best_dist:
    ...         best_idx, best_dist = idx, dist
    >>> best_idx, best_dist
    (0, 1.25)
    """
    x_2d, x_is_1d = _as_float_2d(x, "x")
    if x_2d.shape[1] < 1:
        raise ValueError("Input series must be non-empty.")

    if envelope is not None:
        if y is not None or window is not None or itakura_max_slope is not None:
            raise ValueError(
                "envelope cannot be combined with y, window, or itakura_max_slope."
            )
        if len(envelope) != 2:
            raise ValueError("envelope must be a (upper, lower) tuple.")
        upper_raw, lower_raw = envelope
        upper_2d, upper_is_1d = _as_float_2d(upper_raw, "envelope[0]")
        lower_2d, lower_is_1d = _as_float_2d(lower_raw, "envelope[1]")
        if upper_is_1d != lower_is_1d or upper_2d.shape != lower_2d.shape:
            raise ValueError(
                "envelope upper and lower arrays must have the same shape."
            )
        if upper_is_1d != x_is_1d or upper_2d.shape != x_2d.shape:
            raise ValueError(
                f"envelope shape {np.asarray(upper_raw).shape} does not match "
                f"x shape {np.asarray(x).shape}."
            )
        if np.any(lower_2d > upper_2d):
            raise ValueError("envelope lower bound must not exceed upper bound.")
    else:
        if y is None:
            raise ValueError("Either y or envelope must be provided.")
        y_2d, y_is_1d = _as_float_2d(y, "y")
        if y_is_1d != x_is_1d or y_2d.shape[0] != x_2d.shape[0]:
            raise ValueError(
                "x and y must have the same number of dimensions and channels."
            )
        _validate_band_params(x_2d.shape[1], y_2d.shape[1], window, itakura_max_slope)
        j_start, j_end = create_band_bounds(
            x_2d.shape[1], y_2d.shape[1], window, itakura_max_slope
        )
        upper_2d, lower_2d = _compute_envelope_2d(y_2d, j_start, j_end)

    return float(
        _lb_keogh_from_envelope_2d(x_2d, upper_2d, lower_2d, float(best_so_far))
    )
