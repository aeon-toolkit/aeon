"""General utils for self_supervised."""

__all__ = ["z_normalization"]

import numpy as np


def z_normalization(X, axis=1):
    """Z-Normalize collection of time series.

    Parameters
    ----------
    X : np.ndarray
        The input collection of time series. The default ``axis=1`` assumes shape
        (n_cases, n_timepoints, n_channels), the layout used by TRILITE.
    axis : int, default = 1
        The axis of time, on which z-normalization is performed.

    Returns
    -------
    Normalized version of X.
    """
    X = np.asarray(X)
    # compute statistics in float64 so float32 input does not pick up rounding error
    X64 = X.astype(np.float64, copy=False)
    mean = X64.mean(axis=axis, keepdims=True)
    stds = X64.std(axis=axis, keepdims=True)
    # detect constant series exactly instead of relying on a tolerance
    constant = X.max(axis=axis, keepdims=True) == X.min(axis=axis, keepdims=True)
    stds = np.where(constant, 1.0, stds)
    mean = np.where(constant, X64, mean)
    out = (X64 - mean) / stds
    if np.issubdtype(X.dtype, np.floating):
        out = out.astype(X.dtype, copy=False)
    return out
