"""Split function."""


def split_series(X, n_intervals):
    """Split a time series into approximately equal intervals.

    Interval ``i`` starts at ``floor(i * n_timepoints / n_intervals)``. The bounds are
    computed with integer arithmetic so that exactly ``n_intervals`` intervals are
    returned.

    Parameters
    ----------
    X : a numpy array of shape = [n_timepoints]
    n_intervals : int
        The number of intervals to split X into.

    Returns
    -------
    output : list of n_intervals numpy arrays
        The consecutive intervals of X.
    """
    n_timepoints = len(X)
    return [
        X[(i * n_timepoints) // n_intervals : ((i + 1) * n_timepoints) // n_intervals]
        for i in range(n_intervals)
    ]
