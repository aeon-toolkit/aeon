"""Functions to compute thresholds to convert anomaly scores to binary predictions."""

from __future__ import annotations

__maintainer__ = ["SebastianSchmidl"]
__all__ = [
    "percentile_threshold",
    "sigma_threshold",
    "top_k_points_threshold",
    "top_k_ranges_threshold",
]


import warnings

import numpy as np


def percentile_threshold(y_score: np.ndarray, percentile: int) -> float:
    """Calculate a threshold based on a percentile of the anomaly scores.

    Uses the xth-percentile of the anomaly scoring as threshold ignoring NaNs and using
    a linear interpolation.

    Parameters
    ----------
    y_score : np.ndarray
        Anomaly scores for each point of the time series of shape (n_instances,).
    percentile : int
        Percentile to use as threshold between 0 and 100.

    Returns
    -------
    float
        Threshold based on the percentile.
    """
    return np.nanpercentile(y_score, percentile)


def sigma_threshold(y_score: np.ndarray, factor: float = 2) -> float:
    r"""Calculate a threshold based on the standard deviation of the anomaly scores.

    Computes a threshold :math:``\theta`` based on the anomaly scoring's mean
    :math:``\mu_s`` and the standard deviation :math:``\sigma_s``, ignoring NaNs:

    .. math::
       \theta = \mu_{s} + x \cdot \sigma_{s}

    Parameters
    ----------
    y_score : np.ndarray
        Anomaly scores for each point of the time series of shape (n_instances,).
    factor : float
        Number of standard deviations to use as threshold (:math:``x``).

    Returns
    -------
    float
        Threshold based on the standard deviation.
    """
    return np.nanmean(y_score) + factor * np.nanstd(y_score)


def top_k_points_threshold(
    y_true: np.ndarray, y_score: np.ndarray, k: int | None = None
) -> float:
    """Calculate a threshold such that at least ``k`` anomalous points are found.

    The anomalies are single-point anomalies.

    The threshold is the ``(1 - k / n_scored) * 100``-th percentile of the anomaly
    scores, using linear interpolation, where ``n_scored`` is the number of scores
    that are not NaN. NaN scores are ignored: they do not count towards ``n_scored``
    and are never flagged as anomalous. If ``k`` is larger than ``n_scored``, the
    lowest score is returned, so that all scored points are flagged. If ``k`` is
    ``None``, the ground truth data is used to calculate the real number of anomalies.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels of shape (n_instances,).
    y_score : np.ndarray
        Anomaly scores for each point of the time series of shape (n_instances,).
    k : optional int
        Number of expected anomalies, between 0 and ``len(y_score)``. If ``k`` is
        ``None``, the ground truth data is used to calculate the real number of
        anomalies.

    Returns
    -------
    float
        Threshold such that there are at least ``k`` anomalous points, or all scored
        points if fewer than ``k`` scores are not NaN. NaN if all scores are NaN.

    Raises
    ------
    ValueError
        If ``k`` is negative or larger than ``len(y_score)``.
    """
    if k is None:
        k = y_true.sum()
    if k < 0 or k > len(y_score):
        raise ValueError(f"k must be between 0 and {len(y_score)}, but got {k}.")
    # np.nanpercentile ignores NaN scores, so take the percentile over the scored
    # points only. Dividing by the full length flagged fewer than k points.
    n_scored = np.count_nonzero(~np.isnan(y_score))
    percentile = (1 - k / n_scored) * 100 if n_scored > 0 else 100
    # k can exceed the number of scored points, which are then all flagged
    return np.nanpercentile(y_score, max(percentile, 0))


def top_k_ranges_threshold(
    y_true: np.ndarray, y_score: np.ndarray, k: int | None = None
) -> float:
    """Calculate a threshold such that at least ``k`` anomalies are found.

    The anomalies are either single-points anomalies or continuous anomalous ranges.

    Computes a threshold based on the number of expected anomalous subsequences /
    ranges (number of anomalies). This method iterates over all possible thresholds
    from high to low to find the first threshold that yields `k` or more continuous
    anomalous ranges. If ``k`` is ``None``, the ground truth data is used to
    calculate the real number of anomalies (anomalous ranges).
    NaN scores are never flagged as anomalous and can separate predicted ranges.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels of shape (n_instances,).
    y_score : np.ndarray
        Anomaly scores for each point of the time series of shape (n_instances,).
    k : optional int
        Number of expected anomalies. If ``k`` is ``None``, the ground truth data
        is used to calculate the real number of anomalies.

    Returns
    -------
    float
        Threshold such that there are at least ``k`` anomalous ranges. If no
        threshold gives ``k`` ranges, a warning is raised and the lowest threshold
        that was tried is returned. With no missing scores, this is the second lowest
        distinct score, or the only score if all scores are equal. With missing scores,
        this is the lowest non-NaN score, or NaN if all scores are missing.
    """
    if k is None:
        k = _count_anomaly_ranges(y_true)
    thresholds = np.unique(y_score)[::-1]

    if len(thresholds) > 1:
        if np.isnan(thresholds[0]):
            # NaNs sort first after reversal and can split ranges at the minimum.
            thresholds = thresholds[1:]
        else:
            # The minimum would flag every point.
            thresholds = thresholds[:-1]
    for t in thresholds:
        y_pred = np.array(y_score >= t, dtype=np.int_)
        detected_n = _count_anomaly_ranges(y_pred)
        if detected_n >= k:
            return t
    warnings.warn(
        f"No threshold gives at least {k} anomalous ranges, returning the lowest "
        "threshold that was tried.",
        stacklevel=2,
    )
    return thresholds[-1]


def _count_anomaly_ranges(y: np.ndarray) -> int:
    """Count the number of continuous anomalous ranges in a binary sequence.

    Parameters
    ----------
    y : np.ndarray
        Binary sequence of shape (n_instances,).

    Returns
    -------
    int
        Number of continuous anomalous ranges.
    """
    return int(np.sum(np.diff(np.r_[0, y, 0]) == 1))
