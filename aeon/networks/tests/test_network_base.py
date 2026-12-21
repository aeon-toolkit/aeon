"""Base for deep learning network base."""

import pytest

from aeon.networks.base import BaseDeepLearningNetwork
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies

__maintainer__ = []


class DummyDeepNetwork(BaseDeepLearningNetwork):
    """A Dummy Deep Network for testing empty base network class save utilities."""

    def __init__(self):
        super().__init__()

    def _check_params(self):
        pass  # no parameters to check for the dummy network

    def build_base_graph(self, x):
        """Build the base graph for the dummy network."""
        import tensorflow as tf

        self._check_params()

        x = tf.keras.layers.Flatten()(x)
        return x

    def build_network(self, input_shape, **kwargs):
        """Build a neural network."""
        import tensorflow as tf

        input_layer = tf.keras.layers.Input(input_shape)
        flatten_layer = self.build_base_graph(input_layer)
        output_layer = tf.keras.layers.Dense(units=10)(flatten_layer)

        return input_layer, output_layer


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_dummy_deep_network():
    """Test the dummy network."""
    dummy_network = DummyDeepNetwork()

    X, y = make_example_3d_numpy()

    input_layer, output_layer = dummy_network.build_network(input_shape=X.shape)

    assert input_layer is not None
    assert output_layer is not None
    assert output_layer.shape[-1] == 10


test_04_error = "Number of units (2) should be the same as number of layers (1)."
test_06_error = (
    "Number of default units (2) should be the same as number of layers (1)."
)
test_09_error = "Number of units (1) should be the same as number of layers (4)."
test_18_error = "Add default value for parameter units or set allow_none=True."
test_19_error = "Add default value for parameter units or set allow_none=True."
test_22_error = "When allow_none=True, no default value should be specified."
test_25_error = "Number of units (2) should be the same as number of conv (3)."
TEST_CASES = [
    # depth = 1
    [1, 16, "units", 8, False, None, [16], None],  # 01
    [1, [16], "units", 8, False, None, [16], None],  # 02
    [1, ("relu",), "activation", "linear", False, None, ["relu"], None],  # 03
    [1, (16, 32), "units", 8, False, None, None, test_04_error],  # 04
    [1, None, "activation", "linear", False, None, ["linear"], None],  # 05
    [1, None, "units", [8, 16], False, None, None, test_06_error],  # 06
    # depth > 1
    [4, False, "use_bias", True, False, None, [False, False, False, False], None],  # 07
    [4, (16, 32, 64, 128), "units", 8, False, None, [16, 32, 64, 128], None],  # 08
    [4, [16], "units", 8, False, None, None, test_09_error],  # 09
    [4, None, "units", 8, False, None, [8, 8, 8, 8], None],  # 10
    [4, None, "units", [1, 2, 3, 4], False, None, [1, 2, 3, 4], None],  # 11
    [4, None, "units", (1, 2, 3, 4), False, None, [1, 2, 3, 4], None],  # 12
    # depth = None
    [None, 16, "units", 8, False, None, 16, None],  # 13
    [
        None,
        (16,),
        "units",
        8,
        False,
        None,
        [
            16,
        ],
        None,
    ],  # 14
    [None, (16, 32), "units", 8, False, None, [16, 32], None],  # 15
    [None, None, "units", 8, False, None, 8, None],  # 16
    [None, None, "units", (8, 16), False, None, [8, 16], None],  # 17
    # default = None => error
    [1, 16, "units", None, False, None, None, test_18_error],  # 18
    [1, None, "units", None, False, None, None, test_19_error],  # 19
    # allow_none = True
    [1, None, "activation", None, True, None, [None], None],  # 20
    [4, None, "activation", None, True, None, [None, None, None, None], None],  # 21
    [1, None, "units", 8, True, None, None, test_22_error],  # 22
    [1, 16, "units", None, True, None, [16], None],  # 23
    [4, 16, "units", None, True, None, [16, 16, 16, 16], None],  # 24
    # depth_str # 25
    [3, [16, 32], "units", 8, False, "number of conv", None, test_25_error],
]


@pytest.mark.parametrize(
    "depth, param, param_name, default, allow_none, depth_str, expected, error",
    TEST_CASES,
)
def test_check_layer_param(
    depth, param, param_name, default, allow_none, depth_str, expected, error
):
    """Test the _check_layer_param method of BaseDeepLearningNetwork."""
    if error is not None:
        with pytest.raises(ValueError) as excinfo:
            BaseDeepLearningNetwork._check_layer_param(
                depth, param, param_name, default, allow_none, depth_str
            )
        assert str(excinfo.value) == error
    else:
        result = BaseDeepLearningNetwork._check_layer_param(
            depth, param, param_name, default, allow_none, depth_str
        )
        assert result == expected

        # check copying behavior for lists
        if isinstance(result, list) and isinstance(param, list):
            result[0] = "modified"
            assert param[0] != "modified"


ENUM = ["relu", "linear", "sigmoid", "tanh"]
test_04_error = f"Invalid activation: 'unknown'. Allowed values are {ENUM}."
test_05_error = f"Invalid activation: 'unknown'. Allowed values are {ENUM}."
test_09_error = f"Invalid activation: 'unknown'. Allowed values are {ENUM}."
test_15_error = f"Invalid activation: 'unknown'. Allowed values are {ENUM}."
test_16_error = f"Invalid activation: 'None'. Allowed values are {ENUM}."
test_17_error = f"Invalid activation: 'None'. Allowed values are {ENUM}."
TEST_ENUM_CASES = [
    # no depth
    [None, "relu", "linear", False, "relu", None],  # 01
    [None, ["relu", "sigmoid"], "linear", False, ["relu", "sigmoid"], None],  # 02
    [None, None, "linear", False, "linear", None],  # 03
    [None, "unknown", "linear", False, None, test_04_error],  # 04
    [None, ["relu", "unknown"], "linear", False, None, test_05_error],  # 05
    # depth = 1
    [1, "relu", "linear", False, ["relu"], None],  # 06
    [1, ["relu"], "linear", False, ["relu"], None],  # 07
    [1, None, "linear", False, ["linear"], None],  # 08
    [1, ["unknown"], "linear", False, None, test_09_error],  # 09
    # allow_none True
    [2, None, None, True, [None, None], None],  # 10
    [None, None, None, True, None, None],  # 11
    [1, "relu", None, True, ["relu"], None],  # 12
    # depth > 1
    [2, ("relu", "sigmoid"), "linear", False, ["relu", "sigmoid"], None],  # 13
    [2, None, "linear", False, ["linear", "linear"], None],  # 14
    [2, ["unknown", "sigmoid"], "linear", False, None, test_15_error],  # 15
    # none in list
    [2, ["sigmoid", None], "linear", False, None, test_16_error],  # 16
    [2, ["sigmoid", None], None, True, None, test_17_error],  # 17
]


@pytest.mark.parametrize(
    "depth, param, default, allow_none, expected, error",
    TEST_ENUM_CASES,
)
def test_check_enum_param(depth, param, default, allow_none, expected, error):
    """Test the _check_enum_param method of BaseDeepLearningNetwork."""
    if error:
        with pytest.raises(ValueError) as excinfo:
            BaseDeepLearningNetwork._check_enum_param(
                depth, param, "activation", ENUM, default, allow_none
            )
        assert str(excinfo.value) == error
    else:
        result = BaseDeepLearningNetwork._check_enum_param(
            depth, param, "activation", ENUM, default, allow_none
        )
        assert result == expected

        # check copying behavior for lists
        if isinstance(result, list) and isinstance(param, list):
            result[0] = "modified"
            assert param[0] != "modified"
