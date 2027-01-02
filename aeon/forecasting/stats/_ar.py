"""Autoregressive forecaster."""

__maintainer__ = ["TonyBagnall"]
__all__ = ["ARForecaster"]

import numpy as np
from numba import njit

from aeon.forecasting.base import BaseForecaster, IterativeForecastingMixin
from aeon.forecasting.utils._ar import (
    VARIANCE_FLOOR,
    ar_forecast,
    ar_ols,
    burg,
    yule_walker,
)

_METHODS = {"burg": 0, "yule_walker": 1, "ols": 2}
_CRITERIA = {"aic": 0, "bic": 1, "aicc": 2}


class ARForecaster(BaseForecaster, IterativeForecastingMixin):
    r"""Autoregressive (AR) forecaster.

    Fits the AR(p) model

    .. math::
        y_t = c + \phi_1 y_{t-1} + \dots + \phi_p y_{t-p} + \varepsilon_t

    and forecasts by running the fitted recursion forward from the end of the
    series. If ``p`` is ``None``, the order is chosen by an information
    criterion (AIC by default, as in R's ``ar``) over ``0..max_p``.

    Three estimators are available:

    - ``"burg"`` (default): Burg's method, which minimises the forward and
      backward prediction errors. The fitted model is always stationary, and
      the estimates are less biased than Yule-Walker on short series or near a
      unit root.
    - ``"yule_walker"``: the Yule-Walker equations on the sample
      autocovariance, solved by the Levinson-Durbin recursion. Also always
      stationary.
    - ``"ols"``: ordinary least squares with an intercept (conditional sum of
      squares). The fitted model is not constrained to be stationary.

    Burg and Yule-Walker give the coefficients of every order in one pass, and
    ``"ols"`` does the same with a single Cholesky factorisation, so selecting
    the order costs little more than fitting one model. With ``"ols"``, all
    orders are scored on the same observations, those after ``max_p``, and the
    selected order is then refitted on all the observations it can use.

    The model is fitted to the series divided by its largest deviation from its
    first value, so the selected order does not depend on its scale. Innovation
    variances below ``VARIANCE_FLOOR`` (1e-10) times the order 0 variance are
    treated as equal: on a noiseless series (a trend, a fixed pattern or a
    sinusoid) the criterion would otherwise reward orders that only fit
    round-off, and with Burg those fits can be explosive.

    ``predict(y)`` uses the fitted coefficients on the last ``p`` values of the
    series passed to it, with no refit, so it can forecast from new data.

    Parameters
    ----------
    p : int or None, default=None
        AR order. If ``None``, the order is selected by ``criterion`` over
        ``0..max_p``.
    max_p : int or None, default=None
        Largest order considered when ``p`` is ``None``. The default is
        ``floor(10 * log10(n))`` for a series of length ``n``. For both default
        and explicit values, the search is capped at ``max(0, (n - 2) // 2)``
        for ``"burg"``, ``n // 4`` for ``"ols"`` and ``n - 1`` for ``"yule_walker"``.

        For example, the default search on a year of hourly data stops at
        lag 39. Set ``max_p=144`` to consider orders up to six days, or
        ``p=144`` to fit all 144 lags without order selection.
    method : {"burg", "yule_walker", "ols"}, default="burg"
        Estimation method.
    criterion : {"aic", "bic", "aicc"}, default="aic"
        Information criterion used to select the order when ``p`` is ``None``.
        With :math:`k = p + 1` parameters (the coefficients and the mean or
        intercept) and :math:`n_{eff}` observations:

        - ``"aic"``: :math:`n_{eff} \log \hat\sigma^2 + 2k`;
        - ``"bic"``: :math:`n_{eff} \log \hat\sigma^2 + k \log n_{eff}`, which
          penalises larger orders more and picks smaller models;
        - ``"aicc"``: AIC plus :math:`2k(k + 1) / (n_{eff} - k - 1)`, a small
          sample correction.
    horizon : int, default=1
        Positive number of steps ahead to forecast. Forecasts more than one step ahead
        run the fitted recursion forward on its own forecasts.

    Attributes
    ----------
    p_ : int
        AR order of the fitted model.
    coef_ : np.ndarray
        Array of shape ``(p_,)``, the coefficients :math:`\phi_1, \dots, \phi_p`.
    intercept_ : float
        The intercept :math:`c`. For ``"burg"`` and ``"yule_walker"`` it is
        :math:`\bar{y}(1 - \sum_j \phi_j)`, where :math:`\bar{y}` is the mean of
        the series.
    sigma2_ : float
        Estimated innovation variance.
    aic_ : float
        AIC of the fitted model, :math:`n_{eff} \log \hat\sigma^2 + 2(p + 1)`,
        whichever ``criterion`` selected the order,
        where :math:`n_{eff}` is ``n`` for ``"burg"`` and ``"yule_walker"`` and
        ``n - p`` for ``"ols"``. The logarithm uses the same variance floor as
        order selection, with a minimum of ``1e-300`` on the rescaled series.
    forecast_ : float
        Forecast ``horizon`` steps ahead of the series seen in ``fit``.

    See Also
    --------
    ARIMA
    TAR

    References
    ----------
    .. [1] Brockwell, P. J. and Davis, R. A. (2016). Introduction to Time Series
       and Forecasting, 3rd edition, Chapter 5. Springer.
    .. [2] Burg, J. P. (1968). A new analysis technique for time series data.
       NATO Advanced Study Institute on Signal Processing.

    Examples
    --------
    >>> from aeon.forecasting.stats import ARForecaster
    >>> from aeon.datasets import load_airline
    >>> y = load_airline()
    >>> forecaster = ARForecaster(p=2)
    >>> round(forecaster.forecast(y), 2)
    437.85
    """

    _tags = {
        "capability:horizon": True,
    }

    def __init__(self, p=None, max_p=None, method="burg", criterion="aic", horizon=1):
        self.p = p
        self.max_p = max_p
        self.method = method
        self.criterion = criterion
        super().__init__(horizon=horizon, axis=1)

    def _fit(self, y, exog=None):
        y = np.ascontiguousarray(y.ravel(), dtype=np.float64)
        n = y.shape[0]
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, (int, np.integer))
            or self.horizon < 1
        ):
            raise ValueError(
                f"horizon must be a positive integer, got {self.horizon!r}."
            )
        if self.method not in _METHODS:
            raise ValueError(
                f"method must be one of {list(_METHODS)}, got {self.method!r}."
            )
        method = _METHODS[self.method]
        if self.criterion not in _CRITERIA:
            raise ValueError(
                f"criterion must be one of {list(_CRITERIA)}, got {self.criterion!r}."
            )
        criterion = _CRITERIA[self.criterion]
        if self.max_p is not None:
            _validate_order(self.max_p, "max_p")
        if self.p is None:
            max_p = (
                int(np.floor(10 * np.log10(n)))
                if self.max_p is None
                else int(self.max_p)
            )
            # Leave enough error pairs for Burg and residual degrees of freedom
            # for OLS, which scores all orders on the last n - max_p observations.
            if self.method == "ols":
                limit = n // 4
            elif self.method == "burg":
                limit = (n - 2) // 2
            else:
                limit = n - 1
            max_p = max(0, min(max_p, limit))
            p = -1
        else:
            p = _validate_order(self.p, "p")
            limit = (n - 1) // 2 if method == 2 else n - 1
            if p > limit:
                raise ValueError(
                    f"A series of length {n} is too short to fit an AR({p}) model "
                    f"with method={self.method!r}."
                )
            max_p = p
        # Fit on a unit scale: the coefficients do not depend on the scale, and
        # the squared values of a very small or large series under- or overflow.
        scale = float(np.max(np.abs(y - y[0])))
        if not (np.isfinite(scale) and scale > 0.0):
            # Constant series need no scaling as each method centres them exactly.
            scale = 1.0
        order, intercept, coef, sigma2, aic = _fit_ar(
            y / scale, p, max_p, method, criterion
        )
        n_eff = n - order if method == 2 else n
        self.p_ = int(order)
        self.intercept_ = float(intercept) * scale
        self.coef_ = coef
        self.sigma2_ = float(sigma2) * scale * scale
        self.aic_ = float(aic) + 2.0 * n_eff * np.log(scale)
        self.forecast_ = float(ar_forecast(y, self.intercept_, coef, self.horizon)[-1])
        return self

    def _predict(self, y, exog=None):
        y = np.ascontiguousarray(y.ravel(), dtype=np.float64)
        if y.shape[0] < self.p_:
            raise ValueError(
                f"predict needs at least p_={self.p_} values, got {y.shape[0]}."
            )
        return float(ar_forecast(y, self.intercept_, self.coef_, self.horizon)[-1])

    def iterative_forecast(
        self,
        y,
        prediction_horizon,
        exog=None,
        *,
        future_exog=None,
    ):
        """Forecast ``prediction_horizon`` steps ahead with one fit on ``y``.

        Runs the fitted recursion forward in a single call, instead of calling
        ``predict`` once per step. ``ARForecaster`` does not support exogenous
        variables, so ``exog`` and ``future_exog`` are accepted for signature
        compatibility only and raise :class:`NotImplementedError` if provided.

        Parameters
        ----------
        y : np.ndarray
            The time series to fit and forecast from.
        prediction_horizon : int
            The number of future time steps to forecast.
        exog : None
            Not supported.
        future_exog : None
            Not supported.

        Returns
        -------
        np.ndarray
            Array of shape ``(prediction_horizon,)``, the forecasts for steps
            ``1..prediction_horizon``.
        """
        if exog is not None or future_exog is not None:
            raise NotImplementedError("ARForecaster does not support exog.")
        if self.horizon != 1:
            raise ValueError(
                "iterative_forecast requires the forecaster to be configured with "
                f"horizon=1, but ARForecaster has horizon={self.horizon}."
            )
        y, _, _ = self._check_iterative_forecast_inputs(
            y, prediction_horizon, None, None
        )
        self.fit(y)
        y = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        return ar_forecast(y, self.intercept_, self.coef_, prediction_horizon)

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
        return [
            {},
            {"p": 2, "method": "ols"},
            {"max_p": 3, "method": "yule_walker", "criterion": "bic", "horizon": 2},
        ]


def _validate_order(value, name):
    """Validate an explicitly supplied AR order or order limit."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return int(value)


@njit(cache=True)
def _ic(n_eff, sigma2, p, criterion, sigma2_0):
    """Information criterion of an AR(p) model; criterion 0 AIC, 1 BIC, 2 AICc.

    ``sigma2_0`` is the order 0 variance. Variances below ``VARIANCE_FLOOR`` times
    it are treated as equal, so that the criterion does not reward fitting
    round-off and the selected order does not depend on the scale of the series.
    """
    floor = max(VARIANCE_FLOOR * sigma2_0, 1e-300)
    if sigma2 < floor:
        sigma2 = floor
    k = p + 1
    fit = n_eff * np.log(sigma2)
    if criterion == 1:
        return fit + k * np.log(n_eff)
    aic = fit + 2.0 * k
    if criterion == 2:
        if n_eff - k - 1 <= 0:
            return np.inf
        return aic + 2.0 * k * (k + 1) / (n_eff - k - 1)
    return aic


@njit(cache=True)
def _fit_ar(y, p, max_p, method, criterion):
    """Fit an AR model of order ``p``, or select the order if ``p < 0``.

    ``method`` is 0 for Burg, 1 for Yule-Walker and 2 for least squares.
    ``criterion`` selects the order: 0 for AIC, 1 for BIC and 2 for AICc.
    Returns ``(order, intercept, coef, sigma2, aic)``.
    """
    n = y.shape[0]
    if method == 2:
        coefs, intercepts, rss = ar_ols(y, max_p, max_p)
        rows = n - max_p
        order = max_p
        if p < 0:
            # Start from order 0, whose criterion is always finite.
            order = 0
            best = _ic(rows, rss[0] / rows, 0, criterion, rss[0] / rows)
            for k in range(1, max_p + 1):
                a = _ic(rows, rss[k] / rows, k, criterion, rss[0] / rows)
                if a < best:
                    best = a
                    order = k
            if order < max_p:
                # Refit the selected order on all the observations it can use.
                coefs, intercepts, rss = ar_ols(y, order, order)
                rows = n - order
        sigma2 = rss[order] / rows
        return (
            order,
            intercepts[order],
            coefs[order, :order].copy(),
            sigma2,
            _ic(rows, sigma2, order, 0, rss[0] / rows),
        )
    if method == 0:
        coefs, sigma2s, _ = burg(y, max_p)
    else:
        coefs, sigma2s, _ = yule_walker(y, max_p)
    order = max_p
    if p < 0:
        order = 0
        best = _ic(n, sigma2s[0], 0, criterion, sigma2s[0])
        for k in range(1, max_p + 1):
            a = _ic(n, sigma2s[k], k, criterion, sigma2s[0])
            if a < best:
                best = a
                order = k
    coef = coefs[order, :order].copy()
    offset = np.float64(y[0])
    mean = offset + np.mean(y - offset)
    intercept = mean * (1.0 - np.sum(coef))
    return (
        order,
        intercept,
        coef,
        sigma2s[order],
        _ic(n, sigma2s[order], order, 0, sigma2s[0]),
    )
