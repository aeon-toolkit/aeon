"""Auto-correlation transformations."""

__maintainer__ = ["TonyBagnall"]
__all__ = ["AutoCorrelationSeriesTransformer"]

import numpy as np
from numba import njit

from aeon.transformations.series.base import BaseSeriesTransformer


class AutoCorrelationSeriesTransformer(BaseSeriesTransformer):
    """Auto-correlation transformer.

    The autocorrelation function (ACF) measures how correlated a time series is
    with itself at different lags. The AutocorrelationTransformer returns
    these values as a series for each lag up to the `n_lags` specified. This transformer
    intentionally uses a simple implementation without use of FFT. For each lag ``k``
    it returns the Pearson correlation of ``x[:-k]`` and ``x[k:]``, with each segment
    centred and scaled by its own mean and variance. This differs from the standard
    estimator (e.g. ``statsmodels.tsa.stattools.acf``), which uses the mean and
    variance of the whole series.

    Parameters
    ----------
    n_lags : int, default=None
        Number of lags to return autocorrelation for. If None, it sets it to max(1,
        n_timepoints/4).

    Examples
    --------
    >>> from aeon.transformations.series._acf import AutoCorrelationSeriesTransformer
    >>> from aeon.datasets import load_airline
    >>> y = load_airline()
    >>> transformer = AutoCorrelationSeriesTransformer(n_lags=12)
    >>> y_hat = transformer.fit_transform(y)
    """

    _tags = {
        "X_inner_type": "np.ndarray",
        "capability:multivariate": True,
        "fit_is_empty": True,
    }

    def __init__(
        self,
        n_lags=None,
    ):
        self.n_lags = n_lags
        super().__init__(axis=1)

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing the core logic, called from transform

        Parameters
        ----------
        X : np.ndarray
            Data to be transformed, shape (n_channels, n_timepoints)
        y : ignored argument for interface compatibility
            Additional data, e.g., labels for transformation

        Returns
        -------
        transformed version of X
        """
        # statsmodels acf function uses min(10 * np.log10(nobs), nobs - 1)
        if self.n_lags is None:
            n_lags = int(max(1, X.shape[1] / 4))
        else:
            n_lags = int(self.n_lags)
        if n_lags < 1:
            n_lags = 1
        if X.shape[1] - n_lags < 3:
            raise ValueError(
                f"The number of lags is too large for the length of the "
                f"series, autocorrelation would be calculated with just "
                f"{X.shape[1] - n_lags} observations."
            )
        return self._acf(X, max_lag=n_lags)

    @staticmethod
    @njit(cache=True, fastmath=True)
    def _acf(X, max_lag):
        n_channels, length = X.shape
        X_t = np.zeros((n_channels, max_lag), dtype=float)

        for i in range(0, n_channels):
            for lag in range(1, max_lag + 1):
                lag_length = length - lag
                x1 = X[i][:-lag]
                x2 = X[i][lag:]
                d1 = x1 - np.mean(x1)
                d2 = x2 - np.mean(x2)
                v1 = np.sum(d1 * d1)
                v2 = np.sum(d2 * d2)
                # Centring first avoids the cancellation in
                # sum(x * x) - sum(x) * mean(x). A segment counts as constant when
                # its variance is within rounding error of its largest value, so the
                # check does not depend on the scale of the data.
                eps = np.finfo(d1.dtype).eps
                v1_is_zero = v1 <= lag_length * (100 * eps * np.max(np.abs(x1))) ** 2
                v2_is_zero = v2 <= lag_length * (100 * eps * np.max(np.abs(x2))) ** 2
                if v1_is_zero and v2_is_zero:  # Both zero variance,
                    # so must be 100% correlated
                    X_t[i][lag - 1] = 1
                elif v1_is_zero or v2_is_zero:  # One zero variance
                    # the other not
                    X_t[i][lag - 1] = 0
                else:
                    X_t[i][lag - 1] = np.sum(d1 * d2) / np.sqrt(v1 * v2)
        return X_t

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        return [{}, {"n_lags": 1}]
