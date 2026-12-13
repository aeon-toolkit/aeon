"""Tests whether various clusterer params work well."""

import numpy as np
import pytest

from aeon.clustering.deep_learning import (
    AEAttentionBiGRUClusterer,
    AEBiGRUClusterer,
    AEDCNNClusterer,
    AEDRNNClusterer,
    AEFCNClusterer,
    AEResNetClusterer,
)
from aeon.testing.testing_config import PR_TESTING
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency not found.",
)
def test_multi_rec_fcn():
    """Check that FCN and ResNet record a multi-reconstruction loss."""
    X = np.random.default_rng(0).random((8, 5, 2))
    clst = AEFCNClusterer(**AEFCNClusterer._get_test_params()[0], loss="multi_rec")
    clst.fit(X)
    assert isinstance(clst.history["loss"][-1], float)

    clst = AEResNetClusterer(
        **AEResNetClusterer._get_test_params()[0], loss="multi_rec"
    )
    clst.fit(X)
    assert isinstance(clst.history["loss"][-1], float)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency not found.",
)
@pytest.mark.parametrize(
    "validation_split",
    [
        pytest.param(
            0,
            marks=pytest.mark.skipif(
                PR_TESTING, reason="slow test, run overnight only"
            ),
        ),
        0.2,
    ],
)
def test_validation_split(validation_split):
    """Check that validation loss is recorded only when validation is enabled."""
    X = np.random.default_rng(0).random((8, 5, 2))

    models = [
        AEFCNClusterer,
        AEResNetClusterer,
        AEDCNNClusterer,
        AEDRNNClusterer,
        AEAttentionBiGRUClusterer,
        AEBiGRUClusterer,
    ]

    for model in models:
        clst = model(**model._get_test_params()[0], validation_split=validation_split)
        clst.fit(X)
        history = clst.history.history
        if validation_split == 0:
            assert all(value is None for value in history.get("val_loss", []))
        else:
            assert "val_loss" in history
            assert len(history["val_loss"]) == len(history["loss"])
            assert all(isinstance(value, float) for value in history["val_loss"])
