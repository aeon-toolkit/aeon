"""Test for the EncoderNetwork class."""

import pytest

from aeon.networks import EncoderNetwork
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize("use_bias", [True, False])
def test_encoder_network_use_bias(use_bias):
    """Test EncoderNetwork applies use_bias to Conv1D and Dense layers."""
    import tensorflow as tf

    input_shape = (100, 5)
    network = EncoderNetwork(use_bias=use_bias)
    input_layer, output_layer = network.build_network(input_shape)
    model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)

    conv_layers = [
        layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv1D)
    ]
    dense_layers = [
        layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)
    ]

    assert len(conv_layers) > 0
    assert len(dense_layers) > 0
    for layer in conv_layers + dense_layers:
        assert layer.use_bias is use_bias
