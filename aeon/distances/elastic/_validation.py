"""Validation helpers for elastic distance parameters."""

__maintainer__ = []

import numpy as np
from numba import njit


# No fastmath here: it includes ``nnan``, which lets the compiler assume
# NaN never occurs and optimise the NaN comparison away. Calling this
# non-fastmath validator from fastmath distance functions is fine, as
# fast-math flags are per instruction.
@njit(cache=True)
def _check_non_negative(value: float, name: str) -> None:
    """Raise if ``value`` is negative or NaN.

    Parameters
    ----------
    value : float
        The parameter value to validate.
    name : str
        The parameter name, used in the error message.

    Raises
    ------
    ValueError
        If ``value`` is negative or NaN.
    """
    if value < 0 or np.isnan(value):
        raise ValueError(name + " must be a non-negative number")
