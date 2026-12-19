"""Tests for all series anomaly detectors."""

from functools import partial

import numpy as np

from aeon.anomaly_detection.series.base import BaseSeriesAnomalyDetector
from aeon.base._base import _clone_estimator
from aeon.base._base_series import VALID_SERIES_INNER_TYPES
from aeon.testing.testing_data import FULL_TEST_DATA_DICT


def _yield_series_anomaly_detection_checks(
    estimator_class, estimator_instances, datatypes
):
    """Yield all anomaly detection checks for an aeon anomaly detector."""
    # only class required
    yield partial(
        check_series_anomaly_detector_overrides_and_tags,
        estimator_class=estimator_class,
    )

    # test class instances
    for i, estimator in enumerate(estimator_instances):
        # test all data types
        for datatype in datatypes[i]:
            yield partial(
                check_series_anomaly_detector_output,
                estimator=estimator,
                datatype=datatype,
            )


def check_series_anomaly_detector_overrides_and_tags(estimator_class):
    """Test compliance with the anomaly detector base class contract."""
    # Test valid tag for X_inner_type
    X_inner_type = estimator_class.get_class_tag(tag_name="X_inner_type")
    if isinstance(X_inner_type, str):
        assert X_inner_type in VALID_SERIES_INNER_TYPES
    else:  # must be a list
        assert all([t in VALID_SERIES_INNER_TYPES for t in X_inner_type])


def check_series_anomaly_detector_output(estimator, datatype):
    """Test series anomaly detector predict and fit_predict output on valid data."""
    estimator = _clone_estimator(estimator)
    X_train, y_train = FULL_TEST_DATA_DICT[datatype]["train"]
    X_test = FULL_TEST_DATA_DICT[datatype]["test"][0]

    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    _assert_series_output(estimator, y_pred, X_test.shape[1])

    if type(estimator)._fit_predict is not BaseSeriesAnomalyDetector._fit_predict:
        estimator_fp = _clone_estimator(estimator)
        y_pred_fp = estimator_fp.fit_predict(X_train, y_train)
        assert estimator_fp.is_fitted
        _assert_series_output(estimator_fp, y_pred_fp, X_train.shape[1])


def _assert_series_output(estimator, y_pred, n_timepoints):
    assert isinstance(y_pred, np.ndarray)
    assert len(y_pred) == n_timepoints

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
