"""Tests for the Weight Normalization layer."""

import os

import pytest

from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="soft dependency tensorflow not found in the system",
)
def test_weight_norm():
    """Test the weight norm layer."""
    import numpy as np
    import tensorflow as tf

    from aeon.utils.networks.weight_norm import _WeightNormalization

    X = np.random.random((10, 10, 5))
    _input = tf.keras.layers.Input((10, 5))
    l1 = _WeightNormalization(
        tf.keras.layers.Conv1D(filters=5, kernel_size=1, dilation_rate=4)
    )(_input)
    model = tf.keras.models.Model(inputs=_input, outputs=l1)
    model.compile(
        loss="mean_squared_error",
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.05),
    )
    assert model is not None
    output = model.predict(X)

    assert output.shape == (
        10,
        10,
        5,
    ), f"Expected output shape (10, 10, 5), but got {output.shape}"
    assert model.layers[1].weights is not None
    assert len(model.layers[1].weights) == 4

    model_path = "test_weight_norm_model.h5"
    model.save(model_path)
    loaded_model = tf.keras.models.load_model(
        model_path, custom_objects={"_WeightNormalization": _WeightNormalization}
    )
    assert loaded_model is not None
    loaded_output = loaded_model.predict(X)
    np.testing.assert_allclose(
        output,
        loaded_output,
        err_msg="Loaded model's output differs from original model's output",
    )
    if os.path.exists(model_path):
        os.remove(model_path)


def _build_weight_norm_model(**conv_kwargs):
    """Build a model with one weight normalised Conv1D layer."""
    import tensorflow as tf

    from aeon.utils.networks.weight_norm import _WeightNormalization

    tf.keras.utils.set_random_seed(0)
    _input = tf.keras.layers.Input((40, 3))
    output = _WeightNormalization(
        tf.keras.layers.Conv1D(filters=4, kernel_size=3, **conv_kwargs)
    )(_input)
    return tf.keras.models.Model(inputs=_input, outputs=output)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="soft dependency tensorflow not found in the system",
)
def test_weight_norm_uses_layer_dilation_and_padding():
    """Test the wrapped layer's dilation_rate and padding change the output."""
    import numpy as np

    X = np.random.default_rng(0).normal(size=(2, 40, 3)).astype("float32")

    m1 = _build_weight_norm_model(dilation_rate=1, padding="causal")
    m2 = _build_weight_norm_model(dilation_rate=4, padding="causal")
    m2.set_weights(m1.get_weights())
    assert not np.allclose(m1(X), m2(X))

    m3 = _build_weight_norm_model(dilation_rate=2, padding="causal")
    m4 = _build_weight_norm_model(dilation_rate=2, padding="same")
    m4.set_weights(m3.get_weights())
    assert not np.allclose(m3(X), m4(X))


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="soft dependency tensorflow not found in the system",
)
def test_weight_norm_causal_padding_ignores_future():
    """Test causal padding does not use future time points."""
    import numpy as np

    X = np.random.default_rng(0).normal(size=(2, 40, 3)).astype("float32")
    X_changed = X.copy()
    X_changed[:, -1, :] += 100.0

    model = _build_weight_norm_model(dilation_rate=2, padding="causal")
    out = np.asarray(model(X))
    out_changed = np.asarray(model(X_changed))

    np.testing.assert_allclose(out[:, :-1], out_changed[:, :-1])
