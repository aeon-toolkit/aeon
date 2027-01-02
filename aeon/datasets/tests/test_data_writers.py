"""Test functions for data writing."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from aeon.datasets import (
    load_from_ts_file,
    save_to_ts_file,
)
from aeon.testing.data_generation import (
    make_example_3d_numpy,
    make_example_3d_numpy_list,
)
from aeon.testing.testing_config import PR_TESTING
from aeon.testing.testing_data import MISSING_VALUES_CLASSIFICATION
from aeon.utils.validation.collection import has_missing, is_univariate


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because of intermittent fail for read/write",
)
@pytest.mark.parametrize("regression", [True, False])
@pytest.mark.parametrize("n_channels", [1, 3])
def test_save_to_ts_file_equal_length(regression, n_channels):
    """Test function to write an equal length classification and regression dataset.

    Creates an equal length problem, writes locally, reloads, then compares data. It
    then deletes the files.
    """
    X, y = make_example_3d_numpy(regression_target=regression, n_channels=n_channels)
    with tempfile.TemporaryDirectory() as tmp:
        save_to_ts_file(
            X=X,
            y=y,
            path=tmp,
            problem_name=f"test_{regression}",
            label_type="regression" if regression else "classification",
        )
        load_path = os.path.join(tmp, f"test_{regression}.ts")
        new_X, new_y = load_from_ts_file(full_file_path_and_name=load_path)
        assert isinstance(new_X, np.ndarray)
        assert isinstance(new_y, np.ndarray)
        assert is_univariate(X) == (n_channels == 1)
        assert is_univariate(new_X) == (n_channels == 1)
        np.testing.assert_array_almost_equal(X, new_X)
        np.testing.assert_array_almost_equal(y, new_y.astype(float))


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because of intermittent fail for read/write",
)
@pytest.mark.parametrize("n_channels", [1, 3])
def test_save_to_ts_file_unequal_length(n_channels):
    """Test function to write an unequal length dataset.

    Creates an unequal length problem, writes locally, reloads, then compares data. It
    then deletes the files.
    """
    X, y = make_example_3d_numpy_list(n_channels=n_channels)
    with tempfile.TemporaryDirectory() as tmp:
        save_to_ts_file(
            X=X, y=y, path=tmp, problem_name="test", label_type="classification"
        )
        load_path = os.path.join(tmp, "test.ts")
        new_X, new_y = load_from_ts_file(full_file_path_and_name=load_path)
        assert isinstance(new_X, list)
        assert len(X) == len(new_X)
        assert isinstance(new_y, np.ndarray)
        assert is_univariate(X) == (n_channels == 1)
        assert is_univariate(new_X) == (n_channels == 1)
        for i in range(len(new_X)):
            assert isinstance(new_X[i], np.ndarray)
            np.testing.assert_array_almost_equal(X[i], new_X[i])
        np.testing.assert_array_equal(y, new_y.astype(float))


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because of intermittent fail for read/write",
)
def test_save_to_ts_file_missing_values():
    """Test function to write an equal length classification dataset with NaNs.

    Writes test data locally, reloads, then compares data. It then deletes the files.
    """
    X, y = MISSING_VALUES_CLASSIFICATION["numpy3D"]["train"]
    with tempfile.TemporaryDirectory() as tmp:
        save_to_ts_file(
            X=X,
            y=y,
            path=tmp,
            problem_name="test_missing",
            label_type="classification",
        )
        load_path = os.path.join(tmp, "test_missing.ts")
        new_X, new_y = load_from_ts_file(full_file_path_and_name=load_path)
        assert isinstance(new_X, np.ndarray)
        assert isinstance(new_y, np.ndarray)
        assert has_missing(X)
        assert has_missing(new_X)
        np.testing.assert_array_almost_equal(X, new_X)
        np.testing.assert_array_almost_equal(y, new_y.astype(float))


def test_save_data_to_ts_file_invalid():
    """Test function to check the handling of invalid inputs by save_to_ts_file."""
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(TypeError, match="Wrong input data type"):
            save_to_ts_file("A string", path=tmp)

        X, _ = make_example_3d_numpy(n_cases=6, n_timepoints=10, n_channels=1)
        y = np.array([0, 1, 1, 0, 1])
        with pytest.raises(
            ValueError,
            match="If y is not None, label_type must be either",
        ):
            save_to_ts_file(X, y, path=tmp)
        with pytest.raises(
            ValueError,
            match="The number of cases in X does not match the number of values in y",
        ):
            save_to_ts_file(X, y, path=tmp, label_type="classification")


@pytest.mark.parametrize(
    "indices",
    [[10, 20, 30], [2, 0, 1], ["case_0", "case_1", "case_2"]],
)
@pytest.mark.parametrize("regression", [False, True])
def test_save_to_ts_file_pandas_series_non_range_index(indices, regression):
    """Ensure save_to_ts_file correctly aligns pd.Series y with non-range indices."""
    X = np.array(
        [
            [[1.0, 2.0]],
            [[3.0, 4.0]],
            [[5.0, 6.0]],
        ]
    )
    if regression:
        labels = [1.5, 2.5, 3.5]
        label_type = "regression"
    else:
        labels = ["class_a", "class_b", "class_a"]
        label_type = "classification"

    y = pd.Series(labels, index=indices)

    with tempfile.TemporaryDirectory() as tmp:
        save_to_ts_file(
            X=X,
            y=y,
            path=tmp,
            problem_name="test_series_index",
            label_type=label_type,
        )
        load_path = os.path.join(tmp, "test_series_index.ts")
        _, loaded_y = load_from_ts_file(full_file_path_and_name=load_path)

        if regression:
            np.testing.assert_array_almost_equal(
                loaded_y.astype(float), np.array(labels)
            )
        else:
            np.testing.assert_array_equal(loaded_y, np.array(labels))


def test_save_to_ts_file_non_ascii_labels(tmp_path):
    """Test that non-ASCII class labels survive a write and load round trip."""
    X = np.arange(8, dtype=float).reshape(2, 1, 4)
    y = np.array(["na\u00efve", "th\u00e9"])
    save_to_ts_file(
        X, y, label_type="classification", path=tmp_path, header="s\u00e9ries"
    )
    X_load, y_load = load_from_ts_file(os.path.join(tmp_path, "data.ts"))
    np.testing.assert_array_equal(X_load, X)
    np.testing.assert_array_equal(y_load, y)


@pytest.mark.parametrize("replace_with", ["NaN", "-1"])
def test_load_from_ts_file_labels_with_missing_markers(tmp_path, replace_with):
    """Test that "nan" and "?" inside a class label are not treated as missing."""
    X = np.arange(8, dtype=float).reshape(2, 1, 4)
    X[0, 0, 1] = np.nan
    y = np.array(["banana", "why?"])
    save_to_ts_file(X, y, label_type="classification", path=tmp_path)
    X_load, y_load = load_from_ts_file(
        os.path.join(tmp_path, "data.ts"), replace_missing_vals_with=replace_with
    )
    np.testing.assert_array_equal(y_load, y)
    assert X_load[0, 0, 1] == -1 if replace_with == "-1" else np.isnan(X_load[0, 0, 1])
