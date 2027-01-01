"""Test DeepAR."""

__maintainer__ = []
__all__ = []

import numpy as np
import pytest

from aeon.datasets import load_airline
from aeon.forecasting.deep_learning._deepar import DeepARForecaster
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize("horizon,window,epochs", [(1, 10, 2), (1, 12, 3), (1, 15, 2)])
def test_deepar_forecaster(horizon, window, epochs):
    """Test DeepARForecaster with different parameter combinations."""
    import tensorflow as tf

    # Load airline dataset
    y = load_airline()

    # Initialize DeepARForecaster
    forecaster = DeepARForecaster(
        horizon=horizon, window=window, n_epochs=epochs, batch_size=16, verbose=0
    )

    # Fit and predict
    forecaster.fit(y)
    prediction = forecaster.predict(y)

    # Basic assertions
    assert prediction is not None
    if isinstance(prediction, tf.Tensor):
        assert not tf.math.is_nan(prediction).numpy()


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_deepar_forecasting_strategies():
    """Check DeepAR produces finite forecasts on the univariate airline series."""
    y = load_airline()[:24]
    prediction_horizon = 2

    forecaster = DeepARForecaster(
        horizon=1,
        window=10,
        n_epochs=1,
        batch_size=16,
        verbose=0,
        random_state=0,
    )

    assert np.isfinite(forecaster.forecast(y))
    assert np.isfinite(forecaster.predict(y))

    for forecast in (forecaster.iterative_forecast, forecaster.direct_forecast):
        predictions = forecast(y, prediction_horizon)
        assert predictions.shape == (prediction_horizon,)
        assert np.isfinite(predictions).all()


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_deepar_save_options_and_predict_paths():
    """Save flags, checkpoint removal, and the _predict input variants."""
    import os
    import tempfile

    y = np.sin(np.arange(40.0) / 4.0) + 2.0

    with pytest.raises(ValueError, match="insufficient for window"):
        DeepARForecaster(window=50, n_epochs=1).fit(y)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = os.path.join(tmp, "")
        f = DeepARForecaster(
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
        assert not os.path.exists(tmp_dir + f.file_name_ + ".keras")

        assert isinstance(f._predict(None), float)
        assert isinstance(f._predict(np.ones(6)), float)
        with pytest.raises(ValueError, match="less than the window size"):
            f._predict(np.ones(3))

        # probabilistic prediction returns both mu and sigma
        f.use_probabilistic = True
        prob = f._predict(None)
        assert np.asarray(prob).size == 2

    with pytest.raises(ValueError, match="No fitted data available"):
        DeepARForecaster(window=4)._predict(None)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_deepar_trains_on_value_at_horizon(tmp_path, monkeypatch):
    """Check each window is paired with the single value ``horizon`` steps after it."""
    import tensorflow as tf

    training_data = {}
    original_fit = tf.keras.Model.fit

    def record_fit(self, X, y, **kwargs):
        training_data.update(X=X, y=y)
        return original_fit(self, X, y, **kwargs)

    monkeypatch.setattr(tf.keras.Model, "fit", record_fit)

    forecaster = DeepARForecaster(
        window=5, horizon=3, n_epochs=1, file_path=f"{tmp_path}/"
    )
    forecaster.fit(np.arange(20.0))

    # The series grows by 1, so the target is the last value of the window plus 3
    expected = training_data["X"][:, -1] + 3
    np.testing.assert_array_equal(training_data["y"][:, 0], expected)
