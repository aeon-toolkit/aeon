"""General numba utilities."""

__maintainer__ = []
__all__ = [
    "is_constant",
    "unique_count",
    "first_order_differences",
    "first_order_differences_2d",
    "first_order_differences_3d",
    "z_normalise_series_with_mean",
    "z_normalise_series",
    "z_normalise_series_with_mean_std",
    "z_normalise_series_2d",
    "z_normalise_series_2d_with_mean_std",
    "z_normalise_series_3d",
    "set_numba_random_seed",
    "choice_log",
    "get_subsequence",
    "get_subsequence_with_mean_std",
    "sliding_mean_std_one_series",
    "combinations_1d",
    "slope_derivative",
    "slope_derivative_2d",
    "slope_derivative_3d",
    "generate_combinations",
    "get_all_subsequences",
    "get_dilated_subsequences",
    "normalise_dilated_subsequences",
    "prime_up_to",
    "is_prime",
]


import numpy as np
from numba import njit, prange
from numpy.random._generator import Generator

import aeon.utils.numba.stats as stats

# Std at or below which numba utilities treat a series as constant.
AEON_NUMBA_STD_THRESHOLD = 1e-8
# Std at or below which check_series_variance and check_collection_variance flag
# non-constant data. Deliberately 10x above AEON_NUMBA_STD_THRESHOLD, so data is
# flagged before it reaches the range treated as constant.
AEON_LOW_VARIANCE_THRESHOLD = 1e-7


@njit(cache=True)
def is_constant(x: np.ndarray) -> bool:
    """Check whether all values in a series are exactly equal.

    Compare each value with the first and stop at the first difference.
    This avoids the rounding errors that can give a constant series a
    non-zero standard deviation.

    Parameters
    ----------
    x : np.ndarray of shape (n_timepoints,)
        The one-dimensional numeric time series to check.

    Returns
    -------
    bool
        True if all values are equal. Empty and single-element arrays return
        True. Longer arrays containing a NaN return False.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import is_constant
    >>> is_constant(np.full(3, 0.1))
    True
    >>> is_constant(np.array([1, 1, 2]))
    False
    """
    for i in range(1, len(x)):
        if x[i] != x[0]:
            return False
    return True


@njit(fastmath=True, cache=True)
def unique_count(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numba unique value count function for a 1d numpy array.

    np.unique() is supported by numba, but the return_counts parameter is not.

    Parameters
    ----------
    X : 1d numpy array
        A 1d numpy array of values

    Returns
    -------
    unique : 1d numpy array
        The unique values in X
    counts : 1d numpy array
        The occurrence count for each unique value in X

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import unique_count
    >>> X = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    >>> unique, counts = unique_count(X)
    """
    if X.shape[0] > 0:
        X = np.sort(X)
        unique = np.zeros(X.shape[0], dtype=X.dtype)
        unique[0] = X[0]
        counts = np.zeros(X.shape[0], dtype=np.intp)
        counts[0] = 1
        uc = 0

        for i in X[1:]:
            if i != unique[uc]:
                uc += 1
                unique[uc] = i
                counts[uc] = 1
            else:
                counts[uc] += 1
        return unique[: uc + 1], counts[: uc + 1]
    return np.zeros(0, dtype=X.dtype), np.zeros(0, dtype=np.intp)


@njit(fastmath=True, cache=True)
def first_order_differences(X: np.ndarray) -> np.ndarray:
    """Numba first order differences function for a 1d numpy array.

    Parameters
    ----------
    X : 1d numpy array
        A 1d numpy array of values

    Returns
    -------
    arr : 1d numpy array of size (X.shape[0] - 1)
        The first order differences of X

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import first_order_differences
    >>> X = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    >>> diff = first_order_differences(X)
    """
    return X[1:] - X[:-1]


@njit(fastmath=True, cache=True)
def first_order_differences_2d(X: np.ndarray) -> np.ndarray:
    """Numba first order differences function for a 2d numpy array.

    Parameters
    ----------
    X : 2d numpy array
        A 2d numpy array of values

    Returns
    -------
    arr : 2d numpy array of shape (X.shape[0], X.shape[1] - 1)
        The first order differences for axis 1 of the input array

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import first_order_differences_2d
    >>> X = np.array([[1, 2, 2, 3, 3, 3, 4, 4, 4, 4], [5, 6, 6, 7, 7, 7, 8, 8, 8, 8]])
    >>> diff = first_order_differences_2d(X)
    """
    return X[:, 1:] - X[:, :-1]


@njit(fastmath=True, cache=True)
def first_order_differences_3d(X: np.ndarray) -> np.ndarray:
    """Numba first order differences function for a 3d numpy array.

    Parameters
    ----------
    X : 3d numpy array
        A 3d numpy array of values

    Returns
    -------
    arr : 2d numpy array of shape (X.shape[0], X.shape[1], X.shape[2] - 1)
        The first order differences for axis 2 of the input array

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import first_order_differences_3d
    >>> X = np.array([[[1, 2, 2, 3, 3, 3, 4, 4, 4, 4], [5, 6, 6, 7, 7, 7, 8, 8, 8, 8]]])
    >>> diff = first_order_differences_3d(X)
    """
    return X[:, :, 1:] - X[:, :, :-1]


@njit(fastmath=True, cache=True, nogil=True)
def _as_normalised_float(X: np.ndarray) -> np.ndarray:
    """Return a float copy of ``X``, in the dtype its z-normalisation should output.

    ``np.zeros(X.shape)`` always returns float64, which silently doubles the memory
    of a float32 input. Dividing by one is the operation the normalisation performs,
    so numpy's promotion rules give the intended output dtype: float32 stays float32,
    and every integer or boolean dtype normalises in float64. Numba supports neither
    ``np.promote_types`` nor ``np.result_type``, so it is also the simplest way to
    ask numpy for that rule from a jitted function.
    """
    return X / 1


@njit(fastmath=True, cache=True, nogil=True)
def _z_normalise_inplace(arr: np.ndarray, series_mean: float, series_std: float):
    """Z-normalise a 1d float array in place, dividing only above the std threshold.

    ``arr`` keeps its own dtype. An in-place operation writes back into the buffer it
    already has, so even if ``series_mean`` and ``series_std``are float64, they cannot
    widen a float32 ``arr`` to float64. In such case, each element is computed in
    float64, then rounded once when it is stored.
    """
    arr -= series_mean
    if series_std > AEON_NUMBA_STD_THRESHOLD:
        arr /= series_std


@njit(fastmath=True, cache=True)
def z_normalise_series_with_mean(X: np.ndarray, series_mean: float) -> np.ndarray:
    """Numba series normalization function for a 1d numpy array with mean.

    Parameters
    ----------
    X : 1d numpy array
        A 1d numpy array of values
    series_mean : float
        The mean of the series

    Returns
    -------
    arr : 1d numpy array
        The normalised series

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import z_normalise_series_with_mean
    >>> from aeon.utils.numba.stats import mean
    >>> X = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    >>> X_norm = z_normalise_series_with_mean(X, mean(X))
    """
    arr = _as_normalised_float(X)
    _z_normalise_inplace(arr, series_mean, stats.std(X))
    return arr


@njit(fastmath=True, cache=True, nogil=True)
def z_normalise_series(X: np.ndarray) -> np.ndarray:
    """Numba series normalization function for a 1d numpy array.

    Parameters
    ----------
    X : 1d numpy array
        A 1d numpy array of values

    Returns
    -------
    arr : 1d numpy array
        The normalised series

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import z_normalise_series
    >>> X = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    >>> X_norm = z_normalise_series(X)
    """
    arr = _as_normalised_float(X)
    _z_normalise_inplace(arr, stats.mean(X), stats.std(X))
    return arr


@njit(fastmath=True, cache=True)
def z_normalise_series_with_mean_std(
    X: np.ndarray, series_mean: float, series_std: float
):
    """
    Numba series normalization function for a 1d numpy array with mean and std.

    Parameters
    ----------
    X : 1d numpy array
        A 1d numpy array of values
    series_mean : float
        The mean of the series
    series_std : float
        The standard deviation of the series

    Returns
    -------
    arr :  1d numpy array
        The normalised series
    """
    arr = _as_normalised_float(X)
    _z_normalise_inplace(arr, series_mean, series_std)
    return arr


@njit(fastmath=True, cache=True)
def z_normalise_series_2d(X: np.ndarray) -> np.ndarray:
    """Numba series normalization function for a 2d numpy array.

    Parameters
    ----------
    X : 2d numpy array
        A 2d numpy array of values

    Returns
    -------
    arr : 2d numpy array
        The normalised series

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import z_normalise_series_2d
    >>> X = np.array([[1, 2, 2, 3, 3, 3, 4, 4, 4, 4], [5, 6, 6, 7, 7, 7, 8, 8, 8, 8]])
    >>> X_norm = z_normalise_series_2d(X)
    """
    arr = _as_normalised_float(X)
    for i in range(X.shape[0]):
        _z_normalise_inplace(arr[i], stats.mean(X[i]), stats.std(X[i]))
    return arr


@njit(fastmath=True, cache=True)
def z_normalise_series_2d_with_mean_std(
    X: np.ndarray, series_mean: np.ndarray, series_std: np.ndarray
) -> np.ndarray:
    """
    Numba series normalization function for a 2d numpy array with means and stds.

    Parameters
    ----------
    X : array, shape = (n_channels, n_timepoints)
        Input array to normalise.
    mean : array, shape = (n_channels)
        Mean of each channel of X.
    std : array, shape = (n_channels)
        Std of each channel of X.

    Returns
    -------
    arr : array, shape = (n_channels, n_timepoints)
        The normalised array
    """
    arr = _as_normalised_float(X)
    for i in range(arr.shape[0]):
        _z_normalise_inplace(arr[i], series_mean[i], series_std[i])
    return arr


@njit(fastmath=True, cache=True)
def z_normalise_series_3d(X: np.ndarray) -> np.ndarray:
    """Numba series normalization function for a 3d numpy array.

    Parameters
    ----------
    X : 3d numpy array
        A 3d numpy array of values

    Returns
    -------
    arr : 3d numpy array
        The normalised series

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import z_normalise_series_3d
    >>> X = np.array([
    ...     [[1, 2, 2, 3, 3, 3, 4, 4, 4, 4], [5, 6, 6, 7, 7, 7, 8, 8, 8, 8]],
    ...     [[4, 4, 4, 4, 3, 3, 3, 2, 2, 1], [8, 8, 8, 8, 7, 7, 7, 6, 6, 5]],
    ... ])
    >>> X_norm = z_normalise_series_3d(X)
    """
    arr = _as_normalised_float(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            _z_normalise_inplace(arr[i, j], stats.mean(X[i, j]), stats.std(X[i, j]))
    return arr


@njit()
def set_numba_random_seed(seed: int) -> None:
    """Set the random seed for numba.

    Parameters
    ----------
    seed : int
        The seed to set.
    """
    if seed is not None:
        np.random.seed(seed)


@njit(fastmath=True, cache=True)
def choice_log(n_choice: int, n_sample: int, random_generator: Generator) -> np.ndarray:
    """Random choice function with log probability rather than uniform.

    To seed the function the `np.random.seed` must be set in a numba function prior to
    calling this i.e. using `set_numba_random_seed`.

    Parameters
    ----------
    n_choice : int
        The number of possible choice. Choices will be made in an array from 0 to
        n_choice-1.
    n_sample : int
        Number of choice to sample.
    random_generator : random_generator

    Returns
    -------
    array
        The randomly chosen samples.
    """
    if n_choice > 1:
        # Define log probas for each choice
        P = np.array([1 / 2 ** np.log(i) for i in range(1, n_choice + 1)])
        # Bring everything between 0 and 1 as a cumulative probability
        P = P.cumsum() / P.sum()
        loc = np.zeros(n_sample, dtype=np.intp)
        for i in prange(n_sample):
            loc[i] = np.where(P >= random_generator.random())[0][0]
        return loc
    else:
        return np.zeros(n_sample, dtype=np.intp)


@njit(fastmath=True, cache=True)
def get_subsequence(
    X: np.ndarray, i_start: int, length: int, dilation: int
) -> np.ndarray:
    """Get a subsequence from a time series given a starting index.

    Parameters
    ----------
    X : array, shape (n_channels, n_timepoints)
        Input time series.
    i_start : int
        A starting index between [0, n_timepoints - (length-1)*dilation]
    length : int
        Length parameter of the subsequence.
    dilation : int
        Dilation parameter of the subsequence.

    Returns
    -------
    values : array, shape (length)
        The resulting subsequence.
    """
    n_channels, _ = X.shape
    values = np.zeros((n_channels, length), dtype=_as_normalised_float(X[:0]).dtype)
    idx = i_start
    for i_length in prange(length):
        values[:, i_length] = X[:, idx]
        idx += dilation

    return values


@njit(fastmath=True, cache=True)
def _centred_window_sums(
    x: np.ndarray, i_start: int, length: int, dilation: int
) -> tuple[float, float, float]:
    """Return the first value of a window and the sums of its centred values.

    The values are centred on the first value of the window. A shift does not change
    the variance, and small centred values give a small rounding error. A constant
    window gives sums of exactly zero.
    """
    shift = np.float64(x[i_start])
    _sum = 0.0
    _sum2 = 0.0
    idx = i_start
    for _ in range(length):
        _d = x[idx] - shift
        _sum += _d
        _sum2 += _d * _d
        idx += dilation
    return shift, _sum, _sum2


@njit(fastmath=True, cache=True)
def get_subsequence_with_mean_std(
    X: np.ndarray, i_start: int, length: int, dilation: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get a subsequence, its mean and std from a time series given a starting index.

    Parameters
    ----------
    X : array, shape (n_channels, n_timepoints)
        Input time series.
    i_start : int
        A starting index between [0, n_timepoints - (length-1)*dilation]
    length : int
        Length parameter of the subsequence.
    dilation : int
        Dilation parameter of the subsequence.

    Returns
    -------
    values : array, shape (n_channels, length)
        The resulting subsequence.
    means : array, shape (n_channels)
        The mean of each channel
    stds : array, shape (n_channels)
        The std of each channel
    """
    n_channels, _ = X.shape
    output_dtype = _as_normalised_float(X[:0]).dtype
    values = np.zeros((n_channels, length), dtype=output_dtype)
    means = np.zeros(n_channels, dtype=output_dtype)
    stds = np.zeros(n_channels, dtype=output_dtype)
    for i_channel in prange(n_channels):
        idx = i_start
        for i_length in prange(length):
            values[i_channel, i_length] = X[i_channel, idx]
            idx += dilation

        _shift, _sum, _sum2 = _centred_window_sums(
            X[i_channel], i_start, length, dilation
        )
        means[i_channel] = _shift + _sum / length
        _s = (_sum2 - _sum * _sum / length) / length
        if _s > AEON_NUMBA_STD_THRESHOLD**2:
            stds[i_channel] = _s**0.5

    return values, means, stds


@njit(fastmath=True, cache=True)
def sliding_mean_std_one_series(
    X: np.ndarray, length: int, dilation: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the mean and standard deviation for all subsequence (l,d) in X.

    Parameters
    ----------
    X : array, shape (n_channels, n_timepoints)
        An input time series
    length : int
        Length of the subsequence
    dilation : int
        Dilation of the subsequence. A value of 1 correspond to no dilation.

    Returns
    -------
    mean : array, shape (n_channels, n_timepoints - (length-1) * dilation)
        The mean of each subsequence with parameter length and dilation in X.
    std : array, shape (n_channels, n_timepoints - (length-1) * dilation)
        The standard deviation of each subsequence with parameter length and dilation
        in X.
    """
    n_channels, n_timepoints = X.shape
    n_subs = n_timepoints - (length - 1) * dilation
    if n_subs <= 0:
        raise ValueError(
            "Invalid input parameter for sliding mean and std computations"
        )
    output_dtype = _as_normalised_float(X[:0]).dtype
    mean = np.zeros((n_channels, n_subs), dtype=output_dtype)
    std = np.zeros((n_channels, n_subs), dtype=output_dtype)

    for i_mod_dil in prange(dilation):
        # Array maintaining indices of a dilated subsequence
        _idx_sub = np.zeros(length, dtype=np.intp)
        for i_length in prange(length):
            _idx_sub[i_length] = (i_length * dilation) + i_mod_dil

        _shift = np.zeros(n_channels)
        _sum = np.zeros(n_channels)
        _sum2 = np.zeros(n_channels)
        # Largest sum of squares since the last direct computation
        _scale = np.zeros(n_channels)

        # Initialize first subsequence if it is valid
        if np.all(_idx_sub < n_timepoints):
            for i_channel in prange(n_channels):
                _sh, _s1, _s2 = _centred_window_sums(
                    X[i_channel], i_mod_dil, length, dilation
                )
                _shift[i_channel] = _sh
                _sum[i_channel] = _s1
                _sum2[i_channel] = _s2
                _scale[i_channel] = _s2

                mean[i_channel, i_mod_dil] = _sh + _s1 / length
                _s = (_s2 - _s1 * _s1 / length) / length
                if _s > AEON_NUMBA_STD_THRESHOLD**2:
                    std[i_channel, i_mod_dil] = _s**0.5

        _idx_sub += dilation
        # As long as subsequences further subsequences are valid
        while np.all(_idx_sub < n_timepoints):
            for i_channel in prange(n_channels):
                _d_new = X[i_channel, _idx_sub[-1]] - _shift[i_channel]
                _d_old = X[i_channel, _idx_sub[0] - dilation] - _shift[i_channel]
                _sum[i_channel] += _d_new - _d_old
                _sum2[i_channel] += (_d_new * _d_new) - (_d_old * _d_old)
                _scale[i_channel] = max(_scale[i_channel], _sum2[i_channel])

                _ss = _sum2[i_channel] - _sum[i_channel] * _sum[i_channel] / length
                # Most digits cancelled, so the updated sums are not reliable.
                # Compute them again directly from the window.
                if _ss < 1e-6 * _scale[i_channel]:
                    _sh, _s1, _s2 = _centred_window_sums(
                        X[i_channel], _idx_sub[0], length, dilation
                    )
                    _shift[i_channel] = _sh
                    _sum[i_channel] = _s1
                    _sum2[i_channel] = _s2
                    _scale[i_channel] = _s2
                    _ss = _s2 - _s1 * _s1 / length
                _s = _ss / length

                mean[i_channel, _idx_sub[0]] = (
                    _shift[i_channel] + _sum[i_channel] / length
                )
                if _s > AEON_NUMBA_STD_THRESHOLD**2:
                    std[i_channel, _idx_sub[0]] = _s**0.5
            _idx_sub += dilation

    return mean, std


@njit(fastmath=True, cache=True)
def normalise_subsequences(X_subs: np.ndarray, X_means: np.ndarray, X_stds: np.ndarray):
    """
    Z-normalise subsequences (by length and dilation) of a time series.

    Parameters
    ----------
    X_subs : array, shape (n_timepoints-(length-1)*dilation, n_channels, length)
        The subsequences of an input time series of size  n_timepoints given the
        length and dilation parameter.
    X_means : array, shape (n_channels, n_timepoints-(length-1)*dilation)
        Mean of the subsequences to normalise.
    X_stds : array, shape (n_channels, n_timepoints-(length-1)*dilation)
        Stds of the subsequences to normalise.

    Returns
    -------
    array, shape = (n_timepoints-(length-1)*dilation, n_channels, length)
        Z-normalised subsequences.
    """
    n_subsequences, n_channels, _ = X_subs.shape
    X_new = _as_normalised_float(X_subs)
    for i_sub in prange(n_subsequences):
        for i_channel in prange(n_channels):
            if X_stds[i_channel, i_sub] > AEON_NUMBA_STD_THRESHOLD:
                _z_normalise_inplace(
                    X_new[i_sub, i_channel],
                    X_means[i_channel, i_sub],
                    X_stds[i_channel, i_sub],
                )
            else:
                X_new[i_sub, i_channel] = 0
    return X_new


@njit(fastmath=True, cache=True)
def get_dilated_subsequences(X: np.ndarray, length: int, dilation: int) -> np.ndarray:
    """
    Copy all the subsequences of a time series given length and dilation values.

    Unlike ``get_all_subsequences``, which returns a strided view of shape
    (n_subsequences, n_channels, length), the copy is laid out as
    (n_channels, length, n_subsequences): the values of the j-th point of all the
    subsequences are contiguous, so a distance computation can loop over the
    subsequences with a unit stride and be vectorised.

    Parameters
    ----------
    X : array, shape = (n_channels, n_timepoints)
        An input time series as (n_channels, n_timepoints).
    length : int
        Length of the subsequences to generate.
    dilation : int
        Dilation parameter to apply when generating the strides.

    Returns
    -------
    array, shape = (n_channels, length, n_timepoints-(length-1)*dilation)
        The subsequences of the input time series, ``X_subs[k, j, i]`` being the
        j-th point of the i-th subsequence of channel k, i.e. ``X[k, i+j*dilation]``.

    Raises
    ------
    ValueError
        If ``X`` has ``(length-1)*dilation`` timepoints or fewer, as it then holds no
        subsequence.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import get_dilated_subsequences
    >>> X = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    >>> X_subs = get_dilated_subsequences(X, 3, 2)
    >>> X_subs.shape
    (1, 3, 4)
    >>> X_subs[0, :, 0]  # first subsequence, X[0, [0, 2, 4]]
    array([1, 3, 5])
    """
    n_channels, n_timepoints = X.shape
    n_subsequences = n_timepoints - (length - 1) * dilation
    if n_subsequences <= 0:
        raise ValueError(
            "The series must have more than (length-1)*dilation timepoints to hold "
            "a subsequence."
        )
    X_subs = np.empty((n_channels, length, n_subsequences), dtype=X.dtype)
    for i_channel in range(n_channels):
        for i_length in range(length):
            i_start = i_length * dilation
            X_subs[i_channel, i_length] = X[
                i_channel, i_start : i_start + n_subsequences
            ]
    return X_subs


@njit(fastmath=True, cache=True)
def normalise_dilated_subsequences(
    X: np.ndarray, X_means: np.ndarray, X_stds: np.ndarray, length: int, dilation: int
) -> np.ndarray:
    """
    Copy and z-normalise all the subsequences of a time series.

    The result has the layout of ``get_dilated_subsequences``, with each subsequence
    z-normalised per channel by the given means and standard deviations, as done by
    ``normalise_subsequences``. Subsequences with a standard deviation below
    ``AEON_NUMBA_STD_THRESHOLD`` are set to zero.

    Parameters
    ----------
    X : array, shape = (n_channels, n_timepoints)
        An input time series as (n_channels, n_timepoints).
    X_means : array, shape (n_channels, n_timepoints-(length-1)*dilation)
        Mean of each subsequence, as given by ``sliding_mean_std_one_series``.
    X_stds : array, shape (n_channels, n_timepoints-(length-1)*dilation)
        Standard deviation of each subsequence.
    length : int
        Length of the subsequences to generate.
    dilation : int
        Dilation parameter to apply when generating the strides.

    Returns
    -------
    array, shape = (n_channels, length, n_timepoints-(length-1)*dilation)
        The z-normalised subsequences, in the float dtype ``X`` normalises to:
        float32 stays float32 and any other dtype gives float64.

    Raises
    ------
    ValueError
        If ``X`` has ``(length-1)*dilation`` timepoints or fewer, as it then holds no
        subsequence.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import (
    ...     normalise_dilated_subsequences,
    ...     sliding_mean_std_one_series,
    ... )
    >>> X = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    >>> X_means, X_stds = sliding_mean_std_one_series(X, 3, 2)
    >>> X_norm = normalise_dilated_subsequences(X, X_means, X_stds, 3, 2)
    >>> X_norm.shape
    (1, 3, 4)
    >>> X_norm[0, :, 0]  # first subsequence, X[0, [0, 2, 4]] z-normalised
    array([-1.22474487,  0.        ,  1.22474487])
    """
    n_channels, n_timepoints = X.shape
    n_subsequences = n_timepoints - (length - 1) * dilation
    if n_subsequences <= 0:
        raise ValueError(
            "The series must have more than (length-1)*dilation timepoints to hold "
            "a subsequence."
        )
    # A one element probe gives the output dtype without copying the whole series
    dtype = _as_normalised_float(X[:1, :1]).dtype
    X_subs = np.empty((n_channels, length, n_subsequences), dtype=dtype)
    inv_stds = np.zeros(n_subsequences, dtype=dtype)
    for i_channel in range(n_channels):
        means = X_means[i_channel]
        # Multiplying by the inverse of the std is what the fastmath division of
        # _z_normalise_inplace compiles to, and it is much cheaper than a division
        # per point. An inverse of zero sets the subsequences below the std threshold
        # to zero.
        for i_sub in range(n_subsequences):
            if X_stds[i_channel, i_sub] > AEON_NUMBA_STD_THRESHOLD:
                inv_stds[i_sub] = 1.0 / X_stds[i_channel, i_sub]
            else:
                inv_stds[i_sub] = 0.0
        for i_length in range(length):
            i_start = i_length * dilation
            x = X[i_channel, i_start : i_start + n_subsequences]
            x_norm = X_subs[i_channel, i_length]
            for i_sub in range(n_subsequences):
                # Two stores, so that a float32 output is rounded at the same steps
                # as in _z_normalise_inplace
                x_norm[i_sub] = x[i_sub] - means[i_sub]
                x_norm[i_sub] *= inv_stds[i_sub]
    return X_subs


@njit(cache=True)
def combinations_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the unique pairs of the 2D array made by concatenating x and y.

    Parameters
    ----------
    x : array, shape=(u)
        A 1D array of values
    y : array, shape=(v)
        A 1D array of values

    Returns
    -------
    array, shape=(w, 2)
        The unique pairs in the concatenation of x and y.

    """
    # Fix issues with multiple length, but could be optimized
    u_x = np.unique(x)
    u_y = np.unique(y)
    u_mask = np.zeros((u_x.shape[0], u_y.shape[0]), dtype=np.bool_)

    for i in range(x.shape[0]):
        u_mask[np.where(u_x == x[i])[0][0], np.where(u_y == y[i])[0][0]] = True
    combinations = np.zeros((u_mask.sum(), 2), dtype=np.intp)
    i_comb = 0
    for i in range(x.shape[0]):
        if u_mask[np.where(u_x == x[i])[0][0], np.where(u_y == y[i])[0][0]]:
            combinations[i_comb, 0] = x[i]
            combinations[i_comb, 1] = y[i]
            u_mask[np.where(u_x == x[i])[0][0], np.where(u_y == y[i])[0][0]] = False
            i_comb += 1
    return combinations


@njit(fastmath=True, cache=True)
def slope_derivative(X: np.ndarray) -> np.ndarray:
    r"""Compute the average of a slope between points.

    a.k.a. slope derivative.

    Computes the average of the slope of the line through the point in question and
    its left neighbour, and the slope of the line through the left neighbour and the
    right neighbour. Proposed in [1] for use in distances i.e. ddtw and wddtw.
    .. math::
    q'_(i) = \frac{{}(q_{i} - q_{i-1} + ((q_{i+1} - q_{i-1}/2)}{2}
    Where q is the original time series and q' is the derived time series.

    Parameters
    ----------
    X : np.ndarray (n_timepoints)
        Time series to take derivative of.

    Returns
    -------
    np.ndarray (n_timepoints - 2)
        Array containing the derivative of X.

    Raises
    ------
    ValueError
        If the time series length has less than 3 points.

    References
    ----------
    .. [1] Keogh, Eamonn & Pazzani, Michael. (2002). Derivative Dynamic Time Warping.
        First SIAM International Conference on Data Mining.
        1. 10.1137/1.9781611972719.1.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import slope_derivative
    >>> X = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    >>> X_der = slope_derivative(X)
    """
    if X.shape[0] < 3:
        raise ValueError("Time series must have at least 3 points.")
    result = np.zeros(X.shape[0] - 2, dtype=_as_normalised_float(X[:0]).dtype)
    for i in range(1, X.shape[0] - 1):
        result[i - 1] = ((X[i] - X[i - 1]) + (X[i + 1] - X[i - 1]) / 2.0) / 2.0
    return result


@njit(fastmath=True, cache=True)
def slope_derivative_2d(X: np.ndarray) -> np.ndarray:
    r"""Compute the average of a slope between points.

    a.k.a. slope derivative.

    Computes the average of the slope of the line through the point in question and
    its left neighbour, and the slope of the line through the left neighbour and the
    right neighbour. Proposed in [1] for use in distances i.e. ddtw and wddtw.
    .. math::
    q'_(i) = \frac{{}(q_{i} - q_{i-1} + ((q_{i+1} - q_{i-1}/2)}{2}
    Where q is the original time series and q' is the derived time series.

    Parameters
    ----------
    X : np.ndarray (n_channels, n_timepoints)
        Time series to take derivative of.

    Returns
    -------
    np.ndarray (n_channels, n_timepoints - 2)
        Array containing the derivative of X.

    Raises
    ------
    ValueError
        If the time series length has less than 3 points.

    References
    ----------
    .. [1] Keogh, Eamonn & Pazzani, Michael. (2002). Derivative Dynamic Time Warping.
        First SIAM International Conference on Data Mining.
        1. 10.1137/1.9781611972719.1.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import slope_derivative_2d
    >>> X = np.array([[1, 2, 2, 3, 3, 3, 4, 4, 4, 4], [5, 6, 6, 7, 7, 7, 8, 8, 8, 8]])
    >>> X_der = slope_derivative_2d(X)
    """
    if X.shape[1] < 3:
        raise ValueError("Time series must have at least 3 points.")
    arr = np.zeros(
        (X.shape[0], X.shape[1] - 2), dtype=_as_normalised_float(X[:0]).dtype
    )
    for i in range(X.shape[0]):
        arr[i] = slope_derivative(X[i])
    return arr


@njit(fastmath=True, cache=True)
def slope_derivative_3d(X: np.ndarray) -> np.ndarray:
    r"""Compute the average of a slope between points.

    a.k.a. slope derivative.

    Computes the average of the slope of the line through the point in question and
    its left neighbour, and the slope of the line through the left neighbour and the
    right neighbour. Proposed in [1] for use in distances i.e. ddtw and wddtw.
    .. math::
    q'_(i) = \frac{{}(q_{i} - q_{i-1} + ((q_{i+1} - q_{i-1}/2)}{2}
    Where q is the original time series and q' is the derived time series.

    Parameters
    ----------
    X : np.ndarray (n_cases, n_channels, n_timepoints)
        Time series to take derivative of.

    Returns
    -------
    np.ndarray (n_cases, n_channels, n_timepoints - 2)
        Array containing the derivative of X.

    Raises
    ------
    ValueError
        If the time series length has less than 3 points.

    References
    ----------
    .. [1] Keogh, Eamonn & Pazzani, Michael. (2002). Derivative Dynamic Time Warping.
        First SIAM International Conference on Data Mining.
        1. 10.1137/1.9781611972719.1.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import slope_derivative_3d
    >>> X = np.array([
    ...     [[1, 2, 2, 3, 3, 3, 4, 4, 4, 4], [5, 6, 6, 7, 7, 7, 8, 8, 8, 8]],
    ...     [[4, 4, 4, 4, 3, 3, 3, 2, 2, 1], [8, 8, 8, 8, 7, 7, 7, 6, 6, 5]],
    ... ])
    >>> X_der = slope_derivative_3d(X)
    """
    if X.shape[2] < 3:
        raise ValueError("Time series must have at least 3 points.")
    arr = np.zeros(
        (X.shape[0], X.shape[1], X.shape[2] - 2),
        dtype=_as_normalised_float(X[:0]).dtype,
    )
    for i in range(X.shape[0]):
        arr[i] = slope_derivative_2d(X[i])
    return arr


@njit(fastmath=True, cache=True)
def _comb(n, k):
    if k < 0 or k > n:
        return 0
    if k > n - k:  # Take advantage of symmetry
        k = n - k
    c = 1
    for i in range(k):
        c = c * (n - i) // (i + 1)
    return c


@njit(fastmath=True, cache=True)
def _next_combination(comb, n, k):
    for i in range(k - 1, -1, -1):
        if comb[i] != i + n - k:
            break
    else:
        return False
    comb[i] += 1
    for j in range(i + 1, k):
        comb[j] = comb[j - 1] + 1
    return True


@njit(fastmath=True, cache=True)
def generate_combinations(n, k):
    """Generate combination for n rows of k.

    numba alternative to
    from itertools import combinations
    indices = np.array([_ for _ in combinations(np.arange(9), 3)])

    Parameters
    ----------
    n: number of integers
    k: number of combinations

    Returns
    -------
    array
        where each row is a unique length k permutation from n.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.utils.numba.general import generate_combinations
    >>> combos=generate_combinations(3,2)
    """
    comb_array = np.arange(k)
    num_combinations = _comb(n, k)  # Using our efficient comb function
    combinations = np.empty((num_combinations, k), dtype=np.intp)

    for idx in range(num_combinations):
        combinations[idx, :] = comb_array
        _next_combination(comb_array, n, k)

    return combinations


@njit(fastmath=True, cache=True)
def get_all_subsequences(X: np.ndarray, length: int, dilation: int) -> np.ndarray:
    """
    Generate a view of subsequcnes from a time series given length and dilation values.

    Parameters
    ----------
    X : array, shape = (n_channels, n_timepoints)
        An input time series as (n_channels, n_timepoints).
    length : int
        Length of the subsequences to generate.
    dilation : int
        Dilation parameter to apply when generating the strides.

    Returns
    -------
    array, shape = (n_timepoints-(length-1)*dilation, n_channels, length)
        The view of the subsequences of the input time series.
    """
    n_features, n_timepoints = X.shape
    s0, s1 = X.strides
    out_shape = (n_timepoints - (length - 1) * dilation, n_features, np.int64(length))
    strides = (s1, s0, s1 * dilation)
    return np.lib.stride_tricks.as_strided(X, shape=out_shape, strides=strides)


@njit(fastmath=True, cache=True)
def prime_up_to(n: int) -> np.ndarray:
    """Check if any number from 1 to n is a prime number and return the ones which are.

    Parameters
    ----------
    n : int
        Number up to which the search for prime number will go

    Returns
    -------
    array
        Prime numbers up to n

    Examples
    --------
    >>> from aeon.utils.numba.general import prime_up_to
    >>> p = prime_up_to(50)
    """
    is_p = np.zeros(n + 1, dtype=np.bool_)
    for i in range(n + 1):
        is_p[i] = is_prime(i)
    return np.where(is_p)[0]


@njit(fastmath=True, cache=True)
def is_prime(n: int) -> bool:
    """Check if the input number is a prime number.

    Parameters
    ----------
    n : int
        The number to test

    Returns
    -------
    bool
        Whether n is a prime number

    Examples
    --------
    >>> from aeon.utils.numba.general import is_prime
    >>> p = is_prime(7)
    """
    if (n % 2 == 0 and n > 2) or n == 0 or n == 1:
        return False
    for i in range(3, int(n**0.5) + 1, 2):
        if not n % i:
            return False
    return True
