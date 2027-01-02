"""Tests for ARForecaster."""

import numpy as np
import pytest

from aeon.datasets import load_airline
from aeon.forecasting.stats import ARForecaster

METHODS = ["burg", "yule_walker", "ols"]


def _simulate_ar(phi, n, seed=0):
    rng = np.random.default_rng(seed)
    p = len(phi)
    e = rng.normal(size=n + 100)
    y = np.zeros(n + 100)
    for t in range(p, n + 100):
        y[t] = np.dot(phi, y[t - p : t][::-1]) + e[t]
    return y[100:]


@pytest.mark.parametrize("method", METHODS)
def test_ar_selects_true_order(method):
    """Order selection finds AR(2) on a long simulated series."""
    y = _simulate_ar([0.6, -0.3], 2000)
    f = ARForecaster(method=method).fit(y)
    assert f.p_ == 2
    np.testing.assert_allclose(f.coef_, [0.6, -0.3], atol=0.05)


@pytest.mark.parametrize("method", METHODS)
def test_ar_selects_order_zero_for_white_noise(method):
    """AIC picks order 0 for most white noise series (about 70% asymptotically)."""
    zero = 0
    for seed in range(50):
        y = np.random.default_rng(seed).normal(size=500) + 10.0
        f = ARForecaster(method=method).fit(y)
        if f.p_ == 0:
            zero += 1
            np.testing.assert_allclose(f.forecast_, np.mean(y))
    assert zero >= 30


@pytest.mark.parametrize("method", METHODS)
def test_ar_selection_is_scale_invariant(method):
    """Rescaling the series does not change the selected model."""
    y = _simulate_ar([0.5, 0.2, -0.2], 300, seed=2)
    scales = (1e-3, 1.0, 1e3)
    fits = [ARForecaster(method=method).fit(y * s) for s in scales]
    assert len({f.p_ for f in fits}) == 1
    for f, s in zip(fits, scales):
        n_eff = len(y) - f.p_ if method == "ols" else len(y)
        np.testing.assert_allclose(f.coef_, fits[1].coef_, rtol=1e-6)
        np.testing.assert_allclose(f.forecast_ / s, fits[1].forecast_, rtol=1e-6)
        np.testing.assert_allclose(f.sigma2_ / s**2, fits[1].sigma2_, rtol=1e-6)
        np.testing.assert_allclose(
            f.aic_ - 2 * n_eff * np.log(s), fits[1].aic_, rtol=1e-6
        )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [1e-160, 1e-80, 1e80])
def test_ar_selection_is_scale_invariant_at_extreme_scales(method, scale):
    """The selected order does not collapse at very small or large scales."""
    y = _simulate_ar([0.6, -0.3], 500, seed=6)
    assert (
        ARForecaster(method=method).fit(y * scale).p_
        == ARForecaster(method=method).fit(y).p_
    )


def _max_root(coef):
    if len(coef) == 0:
        return 0.0
    companion = np.eye(len(coef), k=-1)
    companion[0] = coef
    return np.max(np.abs(np.linalg.eigvals(companion)))


@pytest.mark.parametrize("method", ["burg", "yule_walker"])
@pytest.mark.parametrize("max_p", [None, 40])
@pytest.mark.parametrize(
    "y",
    [
        np.arange(100.0),
        np.arange(100.0) ** 2,
        np.tile([1.0, 2.0, 3.0, 0.0], 50),
        np.sin(0.3 * np.arange(200)),
    ],
    ids=["trend", "quadratic", "period4", "sinusoid"],
)
def test_ar_noiseless_series_give_stationary_bounded_forecasts(method, max_p, y):
    """A numerically exact fit is not extended by fitting round-off.

    Without a relative variance floor, AIC rewarded every further order on these
    series, and Burg selected the largest order with an explosive fit.
    """
    f = ARForecaster(method=method, max_p=max_p).fit(y)
    assert _max_root(f.coef_) < 1
    forecasts = f.iterative_forecast(y, 500)
    assert np.all(np.isfinite(forecasts))
    assert np.max(np.abs(forecasts)) <= 2 * np.max(np.abs(y))


@pytest.mark.parametrize("method", METHODS)
def test_ar_predict_uses_new_series(method):
    """Predict forecasts from the series passed to it, without refitting."""
    y = np.asarray(load_airline(), dtype=np.float64).squeeze()
    f = ARForecaster(p=3, method=method).fit(y[:100])
    new = y[100:]
    expected = f.intercept_ + f.coef_ @ new[-1:-4:-1]
    np.testing.assert_allclose(f.predict(new), expected)
    assert f.predict(new) != f.forecast_


def test_ar_fixed_order_ols_matches_least_squares():
    """OLS with a fixed order matches a direct least squares fit."""
    y = np.asarray(load_airline(), dtype=np.float64).squeeze()
    f = ARForecaster(p=np.int64(2), method="ols").fit(y)
    X = np.column_stack([np.ones(len(y) - 2), y[1:-1], y[:-2]])
    beta = np.linalg.lstsq(X, y[2:], rcond=None)[0]
    np.testing.assert_allclose(np.r_[f.intercept_, f.coef_], beta, rtol=1e-8)


@pytest.mark.parametrize("index", [0, -1])
def test_ar_ols_spikes_match_least_squares(index):
    """An extreme endpoint must not erase variation in the other lag windows."""
    n, p = 100, 5
    y = np.random.default_rng(0).normal(size=n)
    y[index] = 1e8
    X = np.column_stack([np.ones(n - p)] + [y[p - j : n - j] for j in range(1, p + 1)])
    beta, rss, _, _ = np.linalg.lstsq(X, y[p:], rcond=None)
    f = ARForecaster(method="ols", p=p).fit(y)
    np.testing.assert_allclose(np.r_[f.intercept_, f.coef_], beta, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(f.sigma2_, rss[0] / (n - p))


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_ar_invalid_horizon(horizon):
    """Reject invalid forecast horizons before running the recursion."""
    with pytest.raises(ValueError, match="horizon"):
        ARForecaster(p=2, horizon=horizon).fit(np.arange(10.0))


def test_ar_horizon_matches_iterative_forecast():
    """A horizon h forecast equals step h of the iterative forecast."""
    y = np.asarray(load_airline(), dtype=np.float64).squeeze()
    p = 4
    horizons = (1, np.int64(2), 3, 4, 5)
    path = ARForecaster(p=p).iterative_forecast(y, max(horizons))
    for h in horizons:
        assert ARForecaster(p=p, horizon=h).forecast(y) == pytest.approx(path[h - 1])


def test_ar_iterative_forecast_matches_base_mixin():
    """The single-call override gives the same path as predicting step by step."""
    y = np.asarray(load_airline(), dtype=np.float64).squeeze()
    f = ARForecaster(method="ols")
    path = f.iterative_forecast(y, 6)
    ext = y.copy()
    for i in range(6):
        assert f.predict(ext) == pytest.approx(path[i])
        ext = np.append(ext, path[i])


@pytest.mark.parametrize("constant", [0.1, 1e308])
def test_ar_constant_series(constant):
    """A constant fit forecasts the training level even from new input."""
    y = np.full(30, constant)
    for method in METHODS:
        # The input variance check can overflow when summing large constants.
        with np.errstate(over="ignore"):
            f = ARForecaster(method=method).fit(y)
        assert f.p_ == 0
        assert f.forecast_ == pytest.approx(constant)
        assert f.predict(np.array([2.0])) == pytest.approx(constant)


@pytest.mark.parametrize("method", ["burg", "yule_walker"])
def test_ar_mean_with_large_offset(method):
    """The order zero forecast preserves small changes around a large level."""
    y = 1e12 + np.tile([0.0, 0.001, 0.002], 1000)
    f = ARForecaster(method=method, p=0)
    assert f.forecast(y) == y[1]


@pytest.mark.parametrize("method", ["burg", "ols"])
@pytest.mark.parametrize("max_p", [None, np.int64(50)])
def test_ar_max_p_reduced_for_short_series(method, max_p):
    """The automatic search stops at the method's limit on short series."""
    y = np.random.default_rng(5).normal(size=10)
    f = ARForecaster(method=method, max_p=max_p).fit(y)
    limit = len(y) // 4 if method == "ols" else (len(y) - 2) // 2
    assert f.p_ == limit


@pytest.mark.parametrize("method", ["burg", "ols"])
@pytest.mark.parametrize("n", [2, 3])
def test_ar_forecasts_mean_for_very_short_series(method, n):
    """With too few observations for order selection, forecast the mean."""
    y = np.arange(n, dtype=float)
    f = ARForecaster(method=method).fit(y)
    assert f.p_ == 0
    assert f.forecast_ == pytest.approx(y.mean())


def test_burg_fixed_order_above_search_limit():
    """A fixed AR(1) can still extrapolate two alternating observations."""
    y = np.array([0.0, 1.0])
    f = ARForecaster(p=1).fit(y)
    assert f.p_ == 1
    assert f.forecast_ == pytest.approx(y[0])


def test_burg_selects_long_seasonal_lag():
    """An explicit max_p lets AIC select a seasonal lag beyond the default range."""
    lag = 144
    phi = np.zeros(lag)
    phi[-1] = 0.8
    y = _simulate_ar(phi, n=365 * 24)
    f = ARForecaster(max_p=lag).fit(y)
    assert f.p_ == lag
    assert f.coef_[-1] == pytest.approx(phi[-1], abs=0.05)


@pytest.mark.parametrize("method", METHODS)
def test_ar_bic_selects_smaller_orders(method):
    """BIC never selects a larger order than AIC and finds AR(2) on a long series."""
    for seed in range(20):
        y = np.random.default_rng(seed).normal(size=300)
        p_aic = ARForecaster(method=method).fit(y).p_
        p_bic = ARForecaster(method=method, criterion="bic").fit(y).p_
        p_aicc = ARForecaster(method=method, criterion="aicc").fit(y).p_
        assert p_bic <= p_aicc <= p_aic
    y = _simulate_ar([0.6, -0.3], 2000)
    assert ARForecaster(method=method, criterion="bic").fit(y).p_ == 2


def test_ar_aicc_on_short_series():
    """AICc stays finite for the orders a short series supports."""
    y = np.random.default_rng(5).normal(size=8)
    # Yule-Walker allows candidate orders for which AICc is undefined.
    f = ARForecaster(method="yule_walker", criterion="aicc").fit(y)
    # aic_ is plain AIC whatever the criterion, so check the AICc itself
    k = f.p_ + 1
    assert len(y) - k - 1 > 0
    aicc = len(y) * np.log(f.sigma2_) + 2 * k + 2 * k * (k + 1) / (len(y) - k - 1)
    assert np.isfinite(aicc)


def test_ar_invalid_parameters():
    """Invalid parameters and inputs raise informative errors."""
    y = np.random.default_rng(4).normal(size=20)
    with pytest.raises(ValueError, match="method"):
        ARForecaster(method="mle").fit(y)
    with pytest.raises(ValueError, match="criterion"):
        ARForecaster(criterion="hqic").fit(y)
    with pytest.raises(ValueError, match="p must be"):
        ARForecaster(p=-1).fit(y)
    with pytest.raises(ValueError, match="too short"):
        ARForecaster(p=10, method="ols").fit(y)
    with pytest.raises(ValueError, match="max_p must be"):
        ARForecaster(p=2, max_p=-1).fit(y)
    for kwargs in ({}, {"max_p": 3}):
        with pytest.raises(ValueError):
            ARForecaster(**kwargs).fit(np.array([]))
    f = ARForecaster(p=5).fit(y)
    with pytest.raises(ValueError, match="at least"):
        f.predict(y[:3])
    with pytest.raises(NotImplementedError):
        f.iterative_forecast(y, 2, exog=y)


@pytest.mark.parametrize("parameter", ["p", "max_p"])
@pytest.mark.parametrize("value", [-0.5, 1.9, True])
def test_ar_rejects_non_integer_orders(parameter, value):
    """Invalid orders are rejected before coercion."""
    y = np.arange(10.0)
    with pytest.raises(ValueError):
        ARForecaster(**{parameter: value}).fit(y)
