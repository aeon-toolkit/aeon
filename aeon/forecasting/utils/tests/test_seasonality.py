"""Tests for seasonal period estimation."""

import numpy as np
import pytest

from aeon.datasets import load_airline
from aeon.forecasting.utils._seasonality import calc_seasonal_period


def _seasonal(period, n=720, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 10 + np.sin(2 * np.pi * t / period) + noise * rng.standard_normal(n)


@pytest.mark.parametrize("period", [7, 12, 23, 24, 25, 48, 168])
def test_calc_seasonal_period_recovers_period(period):
    """Periods below, at and above the old limit of 24 are found."""
    assert calc_seasonal_period(_seasonal(period)) == period


def test_calc_seasonal_period_with_trend():
    """A linear trend does not hide the season."""
    y = _seasonal(24) + 0.05 * np.arange(720)
    assert calc_seasonal_period(y) == 24


def test_calc_seasonal_period_airline():
    """The monthly airline data has a yearly season."""
    assert calc_seasonal_period(load_airline()) == 12


def test_calc_seasonal_period_prefers_shorter_divisor():
    """Daily season is preferred over a slightly stronger weekly peak."""
    t = np.arange(24 * 7 * 8)
    y = np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(2 * np.pi * t / 168)
    assert calc_seasonal_period(y) == 24


@pytest.mark.parametrize(
    ("short", "long", "short_amplitude"), [(24, 168, 0.3), (12, 24, 2.0)]
)
def test_calc_seasonal_period_keeps_longer_period(short, long, short_amplitude):
    """A divisor is not used if it has no peak (24) or only a weak peak (12)."""
    t = np.arange(24 * 7 * 8)
    y = short_amplitude * np.sin(2 * np.pi * t / short) + np.sin(2 * np.pi * t / long)
    assert calc_seasonal_period(y) == long


@pytest.mark.parametrize("seed", range(5))
def test_calc_seasonal_period_noise(seed):
    """White noise has no season."""
    y = np.random.default_rng(seed).standard_normal(720)
    assert calc_seasonal_period(y) == 1


@pytest.mark.parametrize(
    "y",
    [
        np.zeros(100),
        np.full(100, 0.1),
        np.full(100, 1e9 + 0.1),
        np.arange(100.0),
        1e9 + 0.1 * np.arange(1000),
    ],
)
def test_calc_seasonal_period_constant_and_linear(y):
    """Constant and purely linear series have no season."""
    assert calc_seasonal_period(y) == 1


@pytest.mark.parametrize("n", [0, 1, 3, 8])
def test_calc_seasonal_period_short_series(n):
    """Series too short to hold three cycles return 1."""
    assert calc_seasonal_period(np.arange(n, dtype=float)) == 1


def test_calc_seasonal_period_needs_three_cycles():
    """A sharp season is found with three full cycles but not with fewer."""
    noise = 0.1 * np.random.default_rng(0).standard_normal(72)
    y = 5.0 * (np.arange(72) % 24 == 12) + noise
    assert calc_seasonal_period(y) == 24
    assert calc_seasonal_period(y[:71]) == 1


def test_calc_seasonal_period_smooth_season_needs_four_cycles():
    """A sine is not significant with three cycles but is with four."""
    assert calc_seasonal_period(_seasonal(24, n=72)) == 1
    assert calc_seasonal_period(_seasonal(24, n=96)) == 24


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_calc_seasonal_period_scale_invariant(scale):
    """The result does not depend on the units of the series."""
    assert calc_seasonal_period(scale * _seasonal(24)) == 24


def test_calc_seasonal_period_integer_input():
    """Integer series are supported."""
    y = np.round(100 * _seasonal(24)).astype(np.int64)
    assert calc_seasonal_period(y) == 24
