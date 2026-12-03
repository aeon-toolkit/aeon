"""Test deep regressors fall back to the trained model when no checkpoint is saved."""

import glob
import os
import tempfile

import pytest

import aeon.regression.deep_learning as deep_learning
from aeon.regression.deep_learning.base import BaseDeepRegressor
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies

DEEP_ESTIMATORS = [
    getattr(deep_learning, name)
    for name in deep_learning.__all__
    if issubclass(getattr(deep_learning, name), BaseDeepRegressor)
    and getattr(deep_learning, name) is not BaseDeepRegressor
]


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("estimator_class", DEEP_ESTIMATORS)
def test_missing_checkpoint_fallback(estimator_class, monkeypatch):
    """Test fit completes when the best-model checkpoint is never written."""
    # stop the ModelCheckpoint callback being added so no .keras file is
    # written during fit, simulating a checkpoint that was never saved
    monkeypatch.setattr(
        BaseDeepRegressor,
        "_get_model_checkpoint_callback",
        lambda self, callbacks, file_path, file_name: callbacks,
    )
    params = estimator_class._get_test_params()
    if isinstance(params, list):
        params = params[0]

    with tempfile.TemporaryDirectory() as temp:
        temp_dir = os.path.join(temp, "")
        X, y = make_example_3d_numpy(
            n_timepoints=40, return_y=True, regression_target=True
        )
        model = estimator_class(
            **{**params, "n_epochs": 1, "file_path": temp_dir, "callbacks": []}
        )
        model.fit(X, y)

        assert model.model_ is not None
        assert glob.glob(os.path.join(temp_dir, "*.keras")) == []
        assert len(model.predict(X)) == len(y)
