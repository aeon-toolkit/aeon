"""Test TCN."""

__maintainer__ = []
__all__ = []

import pytest

from aeon.datasets import load_airline
from aeon.forecasting.deep_learning._tcn import TCNForecaster
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize("horizon,window,epochs", [(1, 10, 2), (1, 12, 3), (1, 15, 2)])
def test_tcn_forecaster(horizon, window, epochs):
    """Test TCNForecaster with different parameter combinations."""
    # Load airline dataset
    y = load_airline()[:32]

    # Initialize TCNForecaster
    forecaster = TCNForecaster(
        horizon=horizon, window=window, n_epochs=epochs, batch_size=16, verbose=0
    )

    # Fit and predict
    forecaster.fit(y)
    prediction = forecaster.predict(y)

    # Basic assertions
    assert isinstance(prediction, float)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_tcn_forecasting_strategies():
    """Check single-step and iterative forecasts on the univariate airline series."""
    y = load_airline()[:32]
    prediction_horizon = 3

    forecaster = TCNForecaster(
        horizon=1,
        window=10,
        n_epochs=2,
        batch_size=16,
        verbose=0,
    )

    assert isinstance(forecaster.forecast(y), float)
    assert isinstance(forecaster.predict(y), float)

    predictions = forecaster.iterative_forecast(y, prediction_horizon)
    assert len(predictions) == prediction_horizon


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_tcn_save_options_and_predict_paths():
    """Save flags, checkpoint removal, and the _predict input variants."""
    import os
    import tempfile

    import numpy as np

    y = np.sin(np.arange(40.0) / 4.0)

    with pytest.raises(ValueError, match="insufficient for window"):
        TCNForecaster(window=50, n_epochs=1).fit(y)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = os.path.join(tmp, "")
        f = TCNForecaster(
            window=6,
            n_epochs=1,
            batch_size=8,
            metrics=["mae"],
            save_init_model=True,
            save_last_model=True,
            file_path=tmp_dir,
            random_state=0,
        )
        f.fit(y)
        assert os.path.exists(tmp_dir + f.init_file_name + ".keras")
        assert os.path.exists(tmp_dir + f.last_file_name + ".keras")
        # temporary best-model checkpoint was removed after loading
        assert not os.path.exists(tmp_dir + f.file_name_ + ".keras")

        # _predict variants: fitted window, 1D input, too-short input
        assert isinstance(f._predict(None), float)
        assert isinstance(f._predict(np.ones(6)), float)
        with pytest.raises(ValueError, match="less than the window size"):
            f._predict(np.ones(3))

    with pytest.raises(ValueError, match="No fitted data available"):
        TCNForecaster(window=4)._predict(None)
