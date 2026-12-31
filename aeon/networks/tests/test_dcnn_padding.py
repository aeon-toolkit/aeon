"""Tests for the padding options of the DCNN networks."""

import pytest

from aeon.networks import AEDCNNNetwork, DCNNNetwork
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow"], severity="none"),
    reason="soft dependency tensorflow not found in the system",
)
@pytest.mark.parametrize(
    "network, params",
    [
        (DCNNNetwork, {"padding": "valid"}),
        (AEDCNNNetwork, {"padding_encoder": "valid"}),
    ],
)
def test_dcnn_invalid_padding(network, params):
    """Test padding other than "causal" or "same" raises a clear ValueError."""
    with pytest.raises(ValueError, match="must be 'causal' or 'same'"):
        network(n_layers=2, **params).build_network((40, 3))
