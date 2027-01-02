"""Tests for preprocessing time series and collections without an estimator."""

import numpy as np
import pandas as pd
import pytest

from aeon.base import BaseCollectionEstimator
from aeon.utils.numba.general import AEON_LOW_VARIANCE_THRESHOLD
from aeon.utils.preprocessing import preprocess_collection, preprocess_series

SERIES_TAGS = {
    "capability:univariate": True,
    "capability:multivariate": False,
    "capability:missing_values": False,
    "X_inner_type": "np.ndarray",
}
COLLECTION_TAGS = {
    **SERIES_TAGS,
    "capability:unequal_length": False,
    "X_inner_type": "numpy3D",
}
PREPROCESSORS = [
    (preprocess_collection, COLLECTION_TAGS, {}),
    (preprocess_series, SERIES_TAGS, {"axis": 1, "estimator_axis": 1}),
]


def test_preprocess_collection_numpy2d():
    """Univariate cases gain a channel axis without changing their values."""
    n_cases, n_timepoints = 3, 5
    X = np.arange(n_cases * n_timepoints).reshape(n_cases, n_timepoints)
    converted, metadata = preprocess_collection(X, COLLECTION_TAGS)

    np.testing.assert_array_equal(converted, X[:, np.newaxis, :])
    assert metadata == {
        "multivariate": False,
        "missing_values": False,
        "unequal_length": False,
        "n_cases": n_cases,
        "n_channels": 1,
        "n_timepoints": n_timepoints,
    }


def test_preprocess_collection_mixed_np_list():
    """Reshape 1D cases alongside 2D cases without changing the input list."""
    X = [np.arange(5), np.arange(3)[np.newaxis, :]]
    tags = {
        **COLLECTION_TAGS,
        "capability:unequal_length": True,
        "X_inner_type": "np-list",
    }
    converted = preprocess_collection(X, tags, return_metadata=False)

    assert isinstance(converted, list)
    assert X[0].ndim == 1
    for case, original in zip(converted, X, strict=True):
        np.testing.assert_array_equal(case, original.reshape(1, -1))


@pytest.mark.parametrize("unequal", [False, True])
def test_preprocess_collection_inner_type(unequal):
    """Choose an inner type that preserves multivariate cases and missing values."""
    n_channels, n_timepoints = 2, 6
    values = np.arange(n_channels * n_timepoints, dtype=float).reshape(
        n_channels, n_timepoints
    )
    values[0, 0] = np.nan
    X = [pd.DataFrame(values), pd.DataFrame(values[:, 1:] if unequal else values)]
    tags = {
        **COLLECTION_TAGS,
        "capability:multivariate": True,
        "capability:missing_values": True,
        "capability:unequal_length": True,
        "X_inner_type": ["np-list", "numpy3D"],
    }
    converted, metadata = preprocess_collection(X, tags)

    assert isinstance(converted, list if unequal else np.ndarray)
    for case, original in zip(converted, X, strict=True):
        np.testing.assert_array_equal(case, original.to_numpy())
    assert metadata == {
        "multivariate": True,
        "missing_values": True,
        "unequal_length": unequal,
        "n_cases": len(X),
        "n_channels": n_channels,
        "n_timepoints": None if unequal else n_timepoints,
    }


def test_preprocess_collection_unsupported_characteristics():
    """Report all unsupported characteristics together with the estimator name."""
    values = np.array([[1, np.nan, 3], [2, 3, 4]])
    X = [values, values[:, 1:]]
    name = "Example"
    with pytest.raises(ValueError, match="missing values") as exc:
        preprocess_collection(X, COLLECTION_TAGS, estimator_name=name)
    message = str(exc.value)
    assert name in message
    assert "multivariate series" in message
    assert "unequal length" in message


@pytest.mark.parametrize("estimator_axis", [0, 1])
def test_preprocess_series_univariate(estimator_axis):
    """Convert a pandas Series to a single-channel array on the requested axis."""
    X = pd.Series([1.0, np.nan, 3.0])
    tags = {**SERIES_TAGS, "capability:missing_values": True}
    converted, metadata = preprocess_series(X, 0, tags, estimator_axis)

    assert isinstance(converted, np.ndarray)
    np.testing.assert_array_equal(converted, np.expand_dims(X, 1 - estimator_axis))
    assert metadata == {
        "multivariate": False,
        "missing_values": True,
        "n_channels": 1,
        "n_timepoints": len(X),
    }


def test_preprocess_series_multivariate():
    """Transpose channel rows into DataFrame columns while retaining metadata."""
    n_channels, n_timepoints = 2, 5
    X = np.arange(n_channels * n_timepoints).reshape(n_channels, n_timepoints)
    tags = {
        **SERIES_TAGS,
        "capability:multivariate": True,
        "X_inner_type": "pd.DataFrame",
    }
    converted, metadata = preprocess_series(X, axis=1, tags=tags, estimator_axis=0)

    pd.testing.assert_frame_equal(converted, pd.DataFrame(X.T))
    assert metadata == {
        "multivariate": True,
        "missing_values": False,
        "n_channels": n_channels,
        "n_timepoints": n_timepoints,
    }


def test_preprocess_series_allowed_inner_type():
    """Retain an allowed DataFrame even when another inner type is listed first."""
    X = pd.DataFrame({"temperature": [12, 14, 13]})
    tags = {**SERIES_TAGS, "X_inner_type": ["np.ndarray", "pd.DataFrame"]}
    converted = preprocess_series(X, 0, tags, 1, return_metadata=False)
    pd.testing.assert_frame_equal(converted, X.T)


def test_preprocess_series_with_collection_tags():
    """A single query matches its training case after overriding the inner type."""
    tags = BaseCollectionEstimator.get_class_tags()
    X = np.arange(12).reshape(3, -1)
    cases = preprocess_collection(X, tags, return_metadata=False)
    query_tags = {**tags, "X_inner_type": "np.ndarray"}
    query = preprocess_series(X[0], 0, query_tags, 1, return_metadata=False)

    np.testing.assert_array_equal(query, cases[0])


@pytest.mark.parametrize("invalid", [2, 0.5, 1.0, False])
@pytest.mark.parametrize("parameter", ["axis", "estimator_axis"])
def test_preprocess_series_invalid_axis(parameter, invalid):
    """Reject invalid time axes even when the input has only one dimension."""
    axes = {"axis": 0, "estimator_axis": 1}
    axes[parameter] = invalid
    with pytest.raises(ValueError, match=parameter):
        preprocess_series(np.arange(5), tags=SERIES_TAGS, **axes)


@pytest.mark.parametrize("preprocess, tags, kwargs", PREPROCESSORS)
def test_preprocess_univariate_disabled(preprocess, tags, kwargs):
    """Reject univariate data for multivariate-only estimators."""
    tags = {**tags, "capability:univariate": False, "capability:multivariate": True}
    with pytest.raises(ValueError, match="(?i)univariate"):
        preprocess(np.arange(5)[np.newaxis, :], tags=tags, **kwargs)


@pytest.mark.parametrize("preprocess, tags, kwargs", PREPROCESSORS)
def test_preprocess_low_variance(preprocess, tags, kwargs):
    """Warn at the caller about small non-zero variation without rescaling."""
    # The range exceeds the threshold, but the standard deviation is below it.
    X = np.array([[0.0, 1.5 * AEON_LOW_VARIANCE_THRESHOLD]])
    name = "Example"
    with pytest.warns(UserWarning, match="very little variation") as warnings:
        converted = preprocess(
            X, tags=tags, estimator_name=name, return_metadata=False, **kwargs
        )
    assert warnings[0].filename == __file__
    message = str(warnings[0].message)
    assert name in message
    assert f"std <= {AEON_LOW_VARIANCE_THRESHOLD}" in message
    np.testing.assert_array_equal(converted.squeeze(), X.squeeze())


@pytest.mark.parametrize(
    "X, tags, error, message",
    [
        ([], COLLECTION_TAGS, ValueError, "empty"),
        (np.arange(4), COLLECTION_TAGS, TypeError, "2D or 3D"),
        (
            np.arange(4)[None, :],
            {**COLLECTION_TAGS, "X_inner_type": "invalid"},
            ValueError,
            "no valid inner types",
        ),
    ],
)
def test_preprocess_collection_invalid(X, tags, error, message):
    """Reject invalid collections and unsupported inner types."""
    with pytest.raises(error, match=message):
        preprocess_collection(X, tags)


@pytest.mark.parametrize(
    "X, axis, tags, message",
    [
        (pd.Series(["a"]), 0, SERIES_TAGS, "dtype must be numeric"),
        (np.array([1, np.nan]), 0, SERIES_TAGS, "Missing values"),
        (np.arange(4).reshape(2, -1), 1, SERIES_TAGS, "Multivariate data"),
        (
            np.arange(4),
            0,
            {**SERIES_TAGS, "X_inner_type": "invalid"},
            "Unsupported inner type",
        ),
        (np.arange(4), 0, {**SERIES_TAGS, "X_inner_type": []}, "X_inner_type"),
        (np.arange(4), 0, {}, "Tag with name"),
    ],
)
def test_preprocess_series_invalid(X, axis, tags, message):
    """Reject invalid inputs, unsupported series characteristics and invalid tags."""
    with pytest.raises(ValueError, match=message):
        preprocess_series(X, axis, tags, estimator_axis=1)
