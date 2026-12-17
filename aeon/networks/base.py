"""Abstract base class for deep learning networks."""

__maintainer__ = ["hadifawaz1999"]

from abc import ABC, abstractmethod

from aeon.utils.repr import get_unchanged_and_required_params_as_str
from aeon.utils.validation._dependencies import (
    _check_python_version,
    _check_soft_dependencies,
)


class BaseDeepLearningNetwork(ABC):
    """Abstract base class for deep learning networks."""

    _config = {
        "python_dependencies": "tensorflow",
        "python_version": "<3.14",
    }

    @abstractmethod
    def __init__(self):
        _check_soft_dependencies(self._config["python_dependencies"])
        _check_python_version(self._config["python_version"])
        super().__init__()

    def __repr__(self):
        """Format str output like scikit-learn estimators."""
        changed_params = get_unchanged_and_required_params_as_str(self)
        return f"{self.__class__.__name__}({changed_params})"

    @staticmethod
    def _check_layer_param(
        depth: int,
        param: list | int | float | str,
        param_name: str,
        default=None,
        allow_none: bool = False,
        depth_str: str = None,
    ):
        """
        Check and convert a network parameter to a list of length `depth`.

        Parameters
        ----------
        depth : int | None
            The depth of the network (generally self.n_layers).
            If None, depth is not checked and the parameter is not converted.
        param : list | tuple | int | float | str | None
            The parameter to check. Can be a list or a single value of any type.
        param_name : str
            The name of the parameter to check (used for error messages).
        default : list | int | float | str | None = None,
            The default value to use if the parameter is None.
            if None, default value is None, but `allow_none` must be set to True.
        allow_none: bool = False
            Whether to accept None as a valid value.
        depth_str: str | None = None
            The label to use to indicate "the depth" in error messages.
            eg. "number of layers" or "number of blocks".
        """
        depth_str = "number of layers" if depth_str is None else depth_str

        if (default is None) and (not allow_none):
            raise ValueError(
                f"Add default value for parameter {param_name} or set allow_none=True."
            )
        if (allow_none) and (default is not None):
            error = "When allow_none=True, no default value should be specified."
            raise ValueError(error)
        elif param is None:
            param = default
            param_name = f"default {param_name}"

        if isinstance(param, list):
            param_lst = param.copy()
        elif isinstance(param, tuple):
            param_lst = list(param)
        else:
            if depth is None:
                return param
            return [param] * depth

        if depth is None:
            return param_lst

        if len(param_lst) != depth:
            raise ValueError(
                f"Number of {param_name} ({len(param_lst)}) should be"
                f" the same as {depth_str} ({depth})."
            )
        return param_lst

    @staticmethod
    def _check_enum_param(
        depth,
        param,
        param_name,
        valid_values,
        default,
        allow_none=False,
        depth_str=None,
    ):
        """
        Check and convert enum-like parameter to a list of length `depth`.

        Parameters
        ----------
        depth : int | None
            The depth of the network (generally self.n_layers).
            If None, depth is not checked and the parameter is not converted.
        param : list | int | float | str
            The parameter to check. Can be a list or a single value of any type.
        param_name : str
            The name of the parameter to check (used for error messages).
        valid_values : list | tuple
            The list of valid values for the parameter.
        default : list | int | float | str,
            The default value to use if the parameter is None.
        allow_none: bool = False
            Whether to accept None as a valid value.
        depth_str: str = None
            The label to use to indicate "the depth" in error messages.
            eg. "number of layers" or "number of blocks".
        """
        valid_values_ = valid_values
        if allow_none and param is None:
            valid_values_ = list(valid_values) + [None]

        param = BaseDeepLearningNetwork._check_layer_param(
            depth, param, param_name, default, allow_none, depth_str
        )

        p_ = param if isinstance(param, list) else [param]
        for p in p_:
            if p not in valid_values_:
                raise ValueError(
                    f"Invalid {param_name}: '{p}'. Allowed values are {valid_values}."
                )
        return param

    def _check_params(self):
        """Check and convert parameters to lists of length n_layers before building."""
        return

    def build_base_graph(self, x):
        """Construct the network graph without input and output layers.

        Used to embed the network in any larger network

        Parameters
        ----------
        x : tf.Tensor
            The input tensor to the network. Can be
            any tensorflow layer, generally an Input layer.

        Returns
        -------
        x : tf.Tensor
            The last layer of the network, generally used as
            input for the final output layer of the network.
        """
        raise NotImplementedError(
            "build_base_graph must be implemented in the child class."
        )

    @abstractmethod
    def build_network(self, input_shape, **kwargs):
        """
        Construct a network and return its input and output layers.

        Parameters
        ----------
        input_shape : tuple
          shape = (n_timepoints (m), n_channels (d)), the shape of the data fed
          into the input layer.

        Returns
        -------
        input_layer : a keras layer
        output_layer : a keras layer
        """
        ...
