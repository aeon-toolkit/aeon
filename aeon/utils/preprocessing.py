"""Validate and convert time series and collections using estimator tags."""

__all__ = ["preprocess_collection", "preprocess_series"]

import warnings
from functools import partial

import numpy as np
import pandas as pd

from aeon.utils.conversion import (
    convert_collection,
    resolve_equal_length_inner_type,
    resolve_unequal_length_inner_type,
)
from aeon.utils.data_types import VALID_SERIES_INNER_TYPES
from aeon.utils.numba.general import AEON_LOW_VARIANCE_THRESHOLD
from aeon.utils.validation.collection import (
    check_collection_variance,
    get_n_cases,
    get_n_channels,
    get_n_timepoints,
    get_type,
    has_missing,
    is_equal_length,
    is_univariate,
)
from aeon.utils.validation.series import check_series_variance


def preprocess_collection(X, tags, return_metadata=True, estimator_name=None):
    """Check a collection against estimator capabilities and convert its type.

    Parameters
    ----------
    X : collection
        Any type in ``aeon.utils.data_types.COLLECTIONS_DATA_TYPES``. A list of
        one-dimensional arrays is also accepted as a univariate collection.
    tags : dict
        Estimator tags, e.g. from ``estimator.get_tags()``. Must include
        ``X_inner_type``, ``capability:univariate``, ``capability:multivariate``,
        ``capability:missing_values`` and ``capability:unequal_length``.
    return_metadata : bool, default=True
        Whether to return metadata alongside the converted collection.
    estimator_name : str or None, default=None
        Name used in errors and warnings. Defaults to "estimator".

    Returns
    -------
    X : collection
        Input converted to a type allowed by ``X_inner_type``. If several types
        are allowed, the input type is kept when possible.
    metadata : dict
        Only returned if ``return_metadata=True``. Contains ``multivariate``,
        ``missing_values``, ``unequal_length``, ``n_cases``, ``n_channels`` and
        ``n_timepoints`` (None for unequal lengths).

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.base import BaseCollectionEstimator
    >>> from aeon.utils.preprocessing import preprocess_collection
    >>> tags = BaseCollectionEstimator.get_class_tags()
    >>> X, metadata = preprocess_collection(np.arange(12).reshape(3, 4), tags)
    >>> X.shape
    (3, 1, 4)
    >>> metadata["n_cases"]
    3
    """
    if isinstance(X, list):
        if not X:
            raise ValueError("X must not be an empty list.")
        if isinstance(X[0], np.ndarray):
            X = _reshape_np_list(X)

    get_tag = partial(_get_tag, tags)
    metadata = _check_collection(X, get_tag, estimator_name, stacklevel=3)
    X = _convert_collection_type(X, get_tag("X_inner_type"), metadata)
    return (X, metadata) if return_metadata else X


def preprocess_series(
    X, axis, tags, estimator_axis, return_metadata=True, estimator_name=None
):
    """Check a time series against estimator capabilities and convert its type and axis.

    Parameters
    ----------
    X : np.ndarray, pd.Series or pd.DataFrame
        Univariate or multivariate time series.
    axis : int, {0, 1}
        Time axis of the input. Use 0 for time points in rows and 1 for columns.
    tags : dict
        Estimator tags, e.g. from ``estimator.get_tags()``. Must include
        ``X_inner_type``, ``capability:univariate``, ``capability:multivariate``
        and ``capability:missing_values``. When reusing collection tags for a
        single query, override the collection type with a series type, e.g.
        ``{**tags, "X_inner_type": "np.ndarray"}``.
    estimator_axis : int, {0, 1}
        Time axis of the converted series.
    return_metadata : bool, default=True
        Whether to return metadata alongside the converted series.
    estimator_name : str or None, default=None
        Name used in errors and warnings. Defaults to "estimator".

    Returns
    -------
    X : np.ndarray or pd.DataFrame
        Series in an allowed ``X_inner_type`` with time along ``estimator_axis``.
    metadata : dict
        Only returned if ``return_metadata=True``. Contains ``multivariate``,
        ``missing_values``, ``n_channels`` and ``n_timepoints``.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.base import BaseSeriesEstimator
    >>> from aeon.utils.preprocessing import preprocess_series
    >>> tags = BaseSeriesEstimator.get_class_tags()
    >>> X = preprocess_series(np.arange(4), 0, tags, 1, return_metadata=False)
    >>> X.shape
    (1, 4)
    """
    for name, value in (("Input axis", axis), ("estimator_axis", estimator_axis)):
        if not pd.api.types.is_integer(value) or value not in (0, 1):
            raise ValueError(f"{name} should be 0 or 1, saw {value}")

    get_tag = partial(_get_tag, tags)
    metadata = _check_series(X, axis, get_tag, estimator_name, stacklevel=3)
    inner_type = get_tag("X_inner_type")
    if isinstance(inner_type, list) and not inner_type:
        raise ValueError("X_inner_type must contain at least one series type.")
    X = _convert_series(X, axis, inner_type, estimator_axis)
    return (X, metadata) if return_metadata else X


def _get_tag(tags, name):
    """Report missing tags consistently with BaseAeonEstimator.get_tag."""
    if name not in tags:
        raise ValueError(f"Tag with name {name} could not be found.")
    return tags[name]


def _low_variance_message(estimator_name, units):
    """Describe the affected channels and how to rescale them."""
    return (
        f"Data seen by instance of {estimator_name} has one or more "
        f"{units} with very little variation "
        f"(std <= {AEON_LOW_VARIANCE_THRESHOLD}). "
        "Some aeon methods may treat these series as effectively constant. "
        "If this is unintended, rescale (e.g., multiply by a constant) or "
        "normalise your data."
    )


def _get_collection_metadata(X):
    """Describe the cases, channels and time points in a collection."""
    metadata = {}
    metadata["multivariate"] = not is_univariate(X)
    metadata["missing_values"] = has_missing(X)
    metadata["unequal_length"] = not is_equal_length(X)
    metadata["n_cases"] = get_n_cases(X)
    metadata["n_channels"] = get_n_channels(X)
    metadata["n_timepoints"] = (
        None if metadata["unequal_length"] else get_n_timepoints(X)
    )
    return metadata


def _reshape_np_list(X):
    """Give each one-dimensional case a channel axis."""
    if any(x.ndim == 1 for x in X):
        return [x.reshape(1, -1) if x.ndim == 1 else x for x in X]
    return X


def _check_collection(
    X,
    get_tag,
    estimator_name=None,
    *,
    get_metadata=_get_collection_metadata,
    stacklevel=2,
):
    """Check the collection type and capabilities and return its metadata."""
    estimator_name = estimator_name or "estimator"
    get_type(X)
    metadata = get_metadata(X)
    allow_univariate = get_tag("capability:univariate")
    allow_multivariate = get_tag("capability:multivariate")
    allow_missing = get_tag("capability:missing_values")
    allow_unequal = get_tag("capability:unequal_length")

    problems = []
    if metadata["missing_values"] and not allow_missing:
        problems.append("missing values")
    if metadata["multivariate"] and not allow_multivariate:
        problems.append("multivariate series")
    if not metadata["multivariate"] and not allow_univariate:
        problems.append("univariate series")
    if metadata["unequal_length"] and not allow_unequal:
        problems.append("unequal length series")

    if problems:
        problems_and = " and ".join(problems)
        raise ValueError(
            f"Data seen by instance of {estimator_name} has {problems_and}, "
            f"but {estimator_name} cannot handle these characteristics. "
        )

    if not check_collection_variance(X, raise_error=False):
        warnings.warn(
            _low_variance_message(estimator_name, "case/channel pairs"),
            UserWarning,
            stacklevel=stacklevel,
        )

    return metadata


def _convert_collection_type(
    X, inner_type, metadata, *, get_metadata=_get_collection_metadata
):
    """Keep an allowed input type or choose one suitable for the series lengths."""
    if not isinstance(inner_type, list):
        inner_type = [inner_type]
    input_type = get_type(X)

    if input_type in inner_type:
        return X

    if not metadata:
        metadata = get_metadata(X)
    if metadata["unequal_length"]:
        inner_type = resolve_unequal_length_inner_type(inner_type)
    else:
        inner_type = resolve_equal_length_inner_type(inner_type)

    return convert_collection(X, inner_type)


def _check_series(X, axis, get_tag, estimator_name=None, *, stacklevel=2):
    """Check the series type, axis and capabilities and return its metadata."""
    estimator_name = estimator_name or "estimator"
    if axis > 1 or axis < 0:
        raise ValueError(f"Input axis should be 0 or 1, saw {axis}")

    if isinstance(X, np.ndarray):
        if not (
            issubclass(X.dtype.type, np.integer)
            or issubclass(X.dtype.type, np.floating)
        ):
            raise ValueError("dtype for np.ndarray must be float or int")
    elif isinstance(X, pd.Series):
        if not pd.api.types.is_numeric_dtype(X):
            raise ValueError("pd.Series dtype must be numeric")
    elif isinstance(X, pd.DataFrame):
        if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
            raise ValueError("pd.DataFrame dtype must be numeric")
    else:
        raise ValueError(
            f"Input type of X should be one of {VALID_SERIES_INNER_TYPES}, "
            f"saw {type(X)}"
        )

    if X.ndim > 2:
        raise ValueError(
            "X must have at most 2 dimensions for multivariate data, optionally 1 "
            f"for univarate data. Found {X.ndim} dimensions"
        )

    channel_idx = 0 if axis == 1 else 1
    timepoint_idx = 1 if axis == 1 else 0
    n_channels = X.shape[channel_idx] if X.ndim > 1 else 1
    metadata = {
        "multivariate": n_channels > 1,
        "n_channels": n_channels,
        "n_timepoints": X.shape[timepoint_idx] if X.ndim > 1 else X.shape[0],
    }

    if isinstance(X, np.ndarray):
        metadata["missing_values"] = np.isnan(X).any()
    elif isinstance(X, pd.Series):
        metadata["missing_values"] = X.isna().any()
    else:
        metadata["missing_values"] = X.isna().any().any()

    allow_multivariate = get_tag("capability:multivariate")
    allow_univariate = get_tag("capability:univariate")
    allow_missing = get_tag("capability:missing_values")
    if metadata["missing_values"] and not allow_missing:
        raise ValueError(f"Missing values not supported by {estimator_name}")
    if metadata["multivariate"] and not allow_multivariate:
        raise ValueError(f"Multivariate data not supported by {estimator_name}")
    if not metadata["multivariate"] and not allow_univariate:
        raise ValueError(f"Univariate data not supported by {estimator_name}")

    if not check_series_variance(X, axis=axis, raise_error=False):
        warnings.warn(
            _low_variance_message(estimator_name, "channels"),
            UserWarning,
            stacklevel=stacklevel,
        )

    return metadata


def _convert_series(X, axis, inner_type, estimator_axis):
    """Convert a series to an allowed type and orient its time axis."""
    if axis > 1 or axis < 0:
        raise ValueError(f"Input axis should be 0 or 1, saw {axis}")

    if not isinstance(inner_type, list):
        inner_type = [inner_type]
    inner_names = [i.split(".")[-1] for i in inner_type]

    input_type = type(X).__name__
    if input_type not in inner_names:
        if inner_names[0] == "ndarray":
            X = X.to_numpy()
        elif inner_names[0] == "DataFrame":
            # A DataFrame puts one-dimensional input in a column.
            transpose = X.ndim == 1 and axis == 1
            X = pd.DataFrame(X)
            if transpose:
                X = X.T
        else:
            raise ValueError(
                f"Unsupported inner type {inner_names[0]} derived from {inner_type}"
            )

    if X.ndim > 1 and estimator_axis != axis:
        X = X.T
    elif X.ndim == 1 and isinstance(X, np.ndarray):
        X = X[np.newaxis, :] if estimator_axis == 1 else X[:, np.newaxis]

    return X
