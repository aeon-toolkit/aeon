"""Test NBeats."""

import pytest

from aeon.datasets import load_airline
from aeon.forecasting.deep_learning._nbeats import NBeatsForecaster
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.fixture
def short_airline():
    """Return enough airline observations for the tested window and horizon pairs."""
    return load_airline()[:48]


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize(
    "horizon,window,epochs,series_horizon",
    [(3, 10, 2, None), (6, 12, 3, 11), (12, 24, 2, 12), (10, 12, 2, 6)],
)
def test_nbeats_forecaster(short_airline, horizon, window, epochs, series_horizon):
    """Check predict and series-to-series output lengths for different horizons."""
    forecaster = NBeatsForecaster(
        horizon=horizon,
        window=window,
        n_epochs=epochs,
        batch_size=16,
        verbose=0,
    )

    forecaster.fit(short_airline)
    assert forecaster.predict(short_airline).shape == (horizon,)

    if series_horizon is not None:
        predictions = forecaster.series_to_series_forecast(
            y=None, prediction_horizon=series_horizon
        )
        assert predictions.shape == (series_horizon,)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize(
    "stacks",
    [
        ["trend", "seasonality"],
        ["generic"],
        ["trend", "seasonality", "generic"],
    ],
)
def test_nbeats_stack_types(short_airline, stacks):
    """Test NBeatsForecaster with different stack type configurations."""
    horizon = 6

    forecaster = NBeatsForecaster(
        horizon=horizon,
        window=12,
        n_epochs=2,
        batch_size=16,
        stacks=stacks,
        verbose=0,
    )

    forecaster.fit(short_airline)
    assert forecaster.predict(short_airline).shape == (horizon,)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize(
    "share_weights,share_coefficients",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_nbeats_weight_sharing(short_airline, share_weights, share_coefficients):
    """Test NBeatsForecaster with all combinations of weight/coefficient sharing."""
    horizon = 3

    forecaster = NBeatsForecaster(
        horizon=horizon,
        window=10,
        n_epochs=2,
        batch_size=16,
        share_weights=share_weights,
        share_coefficients=share_coefficients,
        verbose=0,
    )

    forecaster.fit(short_airline)
    assert forecaster.predict(short_airline).shape == (horizon,)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_nbeats_insufficient_data():
    """Test that insufficient data raises ValueError."""
    y = load_airline()

    forecaster = NBeatsForecaster(
        horizon=100,
        window=100,
        n_epochs=2,
        batch_size=16,
        verbose=0,
    )

    with pytest.raises(ValueError, match="insufficient"):
        forecaster.fit(y)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize("backcast_loss_weight", [0.0, 0.5, 1.0])
def test_nbeats_backcast_loss_weight(short_airline, backcast_loss_weight):
    """Test NBeatsForecaster with different backcast loss weights."""
    horizon = 3

    forecaster = NBeatsForecaster(
        horizon=horizon,
        window=10,
        n_epochs=2,
        batch_size=16,
        backcast_loss_weight=backcast_loss_weight,
        verbose=0,
    )

    forecaster.fit(short_airline)
    assert forecaster.predict(short_airline).shape == (horizon,)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_nbeats_save_options_and_forecast_paths():
    """Save flags, input validation, and series-to-series input variants."""
    import os
    import tempfile

    import numpy as np

    y = np.sin(np.arange(40.0) / 4.0)

    with pytest.raises(ValueError, match="only supports univariate"):
        NBeatsForecaster(window=6, n_epochs=1)._fit(np.ones((20, 2)))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = os.path.join(tmp, "")
        f = NBeatsForecaster(
            window=6,
            horizon=2,
            n_epochs=1,
            batch_size=8,
            save_init_model=True,
            save_last_model=True,
            file_path=tmp_dir,
            random_state=0,
        )
        f.fit(y)
        assert os.path.exists(tmp_dir + f.init_file_name + ".keras")
        assert os.path.exists(tmp_dir + f.last_file_name + ".keras")
        assert not os.path.exists(tmp_dir + f.file_name_ + ".keras")

        # 2D univariate context, 2D multivariate rejection, too-short input
        out = f._series_to_series_forecast(y.reshape(-1, 1), 2)
        assert out.shape == (2,)
        with pytest.raises(ValueError, match="only supports univariate"):
            f._series_to_series_forecast(np.ones((20, 2)), 2)
        with pytest.raises(ValueError, match="< window"):
            f._series_to_series_forecast(np.ones(3), 2)

    with pytest.raises(ValueError, match="No fitted data available"):
        NBeatsForecaster(window=4)._series_to_series_forecast(None, 2)
