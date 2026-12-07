"""Tests for save/load functionality of LiteTimeRegressor."""

import glob
import os
import tempfile

import numpy as np
import pytest

from aeon.regression.deep_learning import LITETimeRegressor
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_save_load_litetim():
    """Test saving and loading for LiteTimeRegressor."""
    with tempfile.TemporaryDirectory() as temp:
        temp_dir = os.path.join(temp, "")

        X, y = make_example_3d_numpy(
            n_cases=10,
            n_channels=1,
            n_timepoints=12,
            return_y=True,
            regression_target=True,
        )

        # small networks keep the test fast; two members test loading a list
        n_regressors = 2
        model = LITETimeRegressor(
            n_regressors=n_regressors,
            kernel_size=4,
            batch_size=4,
            n_epochs=1,
            random_state=42,
            save_best_model=True,
            file_path=temp_dir,
        )
        model.fit(X, y)

        y_pred_orig = model.predict(X)

        model_files = glob.glob(
            os.path.join(temp_dir, f"{model.best_file_name}*.keras")
        )

        loaded_model = LITETimeRegressor.load_model(model_path=model_files)

        assert isinstance(loaded_model, LITETimeRegressor)
        assert loaded_model.n_regressors == n_regressors

        preds = loaded_model.predict(X)
        assert isinstance(preds, np.ndarray)

        assert len(preds) == len(y)
        np.testing.assert_array_equal(preds, y_pred_orig)
