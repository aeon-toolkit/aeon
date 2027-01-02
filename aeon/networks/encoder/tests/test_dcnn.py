"""Tests for the DCNN Model."""

import random

import pytest

from aeon.networks import DCNNNetwork
from aeon.utils.validation._dependencies import _check_soft_dependencies

_INPUT_SHAPE = (50, 5)


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize(
    "latent_space_dim,n_layers",
    [
        (32, 1),
        (128, 2),
        (256, 3),
        (64, 4),
    ],
)
def test_dcnnnetwork_init(latent_space_dim, n_layers):
    """Test whether DCNNNetwork initializes correctly for various parameters."""
    dcnnnet = DCNNNetwork(
        latent_space_dim=latent_space_dim,
        n_layers=n_layers,
        activation=random.choice(["relu", "tanh"]),
        n_filters=[random.choice([50, 25, 100]) for _ in range(n_layers)],
    )
    model = dcnnnet.build_network(_INPUT_SHAPE)
    assert model is not None


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
@pytest.mark.parametrize("activation", ["relu", "tanh", None])
def test_dcnnnetwork_activations(activation):
    """Test whether DCNNNetwork initializes correctly with different activations."""
    dcnnnet = DCNNNetwork(
        latent_space_dim=64,
        n_layers=2,
        activation=activation,
        n_filters=[50, 50],
    )
    model = dcnnnet.build_network((150, 5))
    assert model is not None


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="Tensorflow soft dependency unavailable.",
)
def test_default_values():
    """Test whether DCNNNetwork initializes correctly with default values."""
    dc = DCNNNetwork()
    _, _ = dc.build_network((150, 5))
    assert dc._dilation_rate == [2, 4, 8, 16]
