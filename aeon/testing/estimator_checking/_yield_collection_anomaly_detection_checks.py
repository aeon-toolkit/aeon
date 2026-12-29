"""Tests for all collection anomaly detectors."""

from functools import partial

import numpy as np

from aeon.base._base import _clone_estimator
from aeon.testing.testing_data import FULL_TEST_DATA_DICT
from aeon.utils.data_types import COLLECTIONS_DATA_TYPES
from aeon.utils.validation.collection import get_n_cases


def _yield_collection_anomaly_detection_checks(
    estimator_class, estimator_instances, datatypes
):
    """Yield all collection anomaly detection checks for an aeon estimator."""
    # only class required
    yield partial(
        check_collection_detector_overrides_and_tags, estimator_class=estimator_class
    )

    # test class instances
    for i, estimator in enumerate(estimator_instances):
        # test all data types
        for datatype in datatypes[i]:
            yield partial(
                check_collection_anomaly_detector_output,
                estimator=estimator,
                datatype=datatype,
            )


def check_collection_detector_overrides_and_tags(estimator_class):
    """Test compliance with the detector base class contract."""
    # Test valid tag for X_inner_type
    X_inner_type = estimator_class.get_class_tag(tag_name="X_inner_type")
    if isinstance(X_inner_type, str):
        assert X_inner_type in COLLECTIONS_DATA_TYPES
    else:  # must be a list
        assert all([t in COLLECTIONS_DATA_TYPES for t in X_inner_type])

    # one of X_inner_types must be capable of storing unequal length
    if estimator_class.get_class_tag("capability:unequal_length"):
        valid_unequal_types = ["np-list", "df-list", "pd-multiindex"]
        if isinstance(X_inner_type, str):
            assert X_inner_type in valid_unequal_types
        else:  # must be a list
            assert any([t in valid_unequal_types for t in X_inner_type])


def check_collection_anomaly_detector_output(estimator, datatype):
    """Test collection anomaly detector predict and fit_predict output on valid data."""
    estimator = _clone_estimator(estimator)
    X_train, y_train = FULL_TEST_DATA_DICT[datatype]["train"]
    X_test = FULL_TEST_DATA_DICT[datatype]["test"][0]

    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    _assert_collection_output(estimator, y_pred, get_n_cases(X_test))

    # Preserve coverage of the base fit_predict implementation.
    estimator_fp = _clone_estimator(estimator)
    y_pred_fp = estimator_fp.fit_predict(X_train, y_train)
    assert estimator_fp.is_fitted
    _assert_collection_output(estimator_fp, y_pred_fp, get_n_cases(X_train))


def _assert_collection_output(estimator, y_pred, n_cases):
    assert isinstance(y_pred, np.ndarray)
    assert len(y_pred) == n_cases

    out_type = estimator.get_tag("anomaly_output_type")
    if out_type == "anomaly_scores":
        assert np.issubdtype(y_pred.dtype, np.floating) or np.issubdtype(
            y_pred.dtype, np.integer
        ), "y_pred must be of floating point or int type"
        assert not np.array_equal(np.unique(y_pred), [0, 1]), (
            "y_pred cannot contain only 0s and 1s"
        )
    elif out_type == "binary":
        assert np.issubdtype(y_pred.dtype, np.integer) or np.issubdtype(
            y_pred.dtype, np.bool_
        ), "y_pred must be of int or bool type for binary output"
        assert all(val in [0, 1] for val in np.unique(y_pred)), (
            "y_pred must contain only 0s, 1s, True, or False"
        )
    else:
        raise ValueError(f"Unknown anomaly output type: {out_type}")
