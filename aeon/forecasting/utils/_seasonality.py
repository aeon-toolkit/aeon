"""Seasonality Tools.

Includes autocorrelation function (ACF) and seasonal period estimation that uses ACF.
"""

import numpy as np
from numba import njit

__all__ = ["acf", "calc_seasonal_period"]


@njit(cache=True, fastmath=True)
def acf(X, max_lag):
    """
    Compute the sample autocorrelation function (ACF) of a time series.

    Up to a specified maximum lag.

    The autocorrelation at lag k is defined as the Pearson correlation
    coefficient between the series and a lagged version of itself.
    If both segments at a given lag have zero variance, the function
    returns 1 for that lag. If only one segment has zero variance,
    the function returns 0.

    Parameters
    ----------
    X : array-like, shape (n_samples,)
        The input time series data.
    max_lag : int
        The maximum lag (number of steps) for which to
        compute the autocorrelation.

    Returns
    -------
    acf_values : np.ndarray, shape (max_lag,)
        The autocorrelation values for lags 1 through `max_lag`.

    Notes
    -----
    The function handles cases where the lagged segments have zero
    variance to avoid division by zero.
    The returned values correspond to
    lags 1, 2, ..., `max_lag` (not including lag 0).
    """
    length = X.shape[0]
    acf_function = np.empty(max_lag, dtype=np.float64)
    eps = 1e-9

    for lag in range(1, max_lag + 1):
        lag_length = length - lag

        s1 = 0.0
        s2 = 0.0
        ss1 = 0.0
        ss2 = 0.0
        s12 = 0.0

        for i in range(lag_length):
            a = X[i]
            b = X[i + lag]
            s1 += a
            s2 += b
            ss1 += a * a
            ss2 += b * b
            s12 += a * b

        v1 = ss1 - (s1 * s1) / lag_length
        v2 = ss2 - (s2 * s2) / lag_length

        if v1 <= eps and v2 <= eps:
            acf_function[lag - 1] = 1.0
        elif v1 <= eps or v2 <= eps:
            acf_function[lag - 1] = 0.0
        else:
            cov = s12 - (s1 * s2) / lag_length
            acf_function[lag - 1] = cov / np.sqrt(v1 * v2)

    return acf_function


@njit(cache=True, fastmath=True)
def calc_seasonal_period(data):
    """
    Estimate the seasonal period of a time series using autocorrelation analysis.

    The function removes a linear trend from the series and computes the
    autocorrelation function (ACF) up to lag ``min(n_samples // 3, 400)``.
    A candidate period is a local peak of the ACF that is above both Bartlett's
    95% significance band and a minimum strength of 0.2. The strongest candidate
    is selected. If a divisor of that lag is also a candidate with at least 0.8
    times its strength, the smallest such divisor is returned instead.

    Parameters
    ----------
    data : array-like, shape (n_samples,)
        The input time series data.

    Returns
    -------
    period : int
        The estimated seasonal period (lag) of the series. Returns 1 if no significant
        peak is detected in the autocorrelation, or if the series is too short.

    Notes
    -----
    At least three full cycles are required to detect a period, and periods
    longer than 400 are not searched. Smooth seasons, such as a sine wave, need
    about four cycles to exceed the significance band.
    """
    n = len(data)
    max_lag = min(n // 3, 400)
    if max_lag < 3:
        return 1

    # remove the least squares linear trend
    t = np.arange(n) - (n - 1) / 2.0
    centred = data - np.mean(data)
    residuals = centred - t * (np.sum(t * centred) / np.sum(t * t))

    # constant and purely linear series only leave rounding error behind
    std = np.std(residuals)
    if std <= 1e-10 * np.max(np.abs(data)):
        return 1

    # scale so that the zero variance tolerance in acf does not depend on units
    r = acf(residuals / std, max_lag + 1)  # r[k - 1] is the ACF at lag k

    candidates = np.zeros(max_lag + 1, dtype=np.bool_)
    best = 1
    squared_sum = r[0] ** 2
    for k in range(2, max_lag + 1):
        band = 1.96 * np.sqrt((1.0 + 2.0 * squared_sum) / n)
        value = r[k - 1]
        if value > r[k - 2] and value >= r[k] and value > max(band, 0.2):
            candidates[k] = True
            if best == 1 or value > r[best - 1]:
                best = k
        squared_sum += value**2

    for k in range(2, best):
        if candidates[k] and best % k == 0 and r[k - 1] >= 0.8 * r[best - 1]:
            return k
    return best
