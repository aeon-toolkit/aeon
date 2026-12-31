"""Tests for check_estimator."""

__maintainer__ = ["MatthewMiddlehurst"]

import pytest

from aeon.anomaly_detection.series.base import BaseSeriesAnomalyDetector
from aeon.clustering import TimeSeriesKMeans
from aeon.forecasting.base import BaseForecaster
from aeon.segmentation import BaseSegmenter
from aeon.testing.estimator_checking import check_estimator, parametrize_with_checks
from aeon.testing.estimator_checking._estimator_checking import _get_check_estimator_ids
from aeon.testing.estimator_checking._yield_anomaly_detection_checks import (
    check_anomaly_detector_overrides_and_tags,
)
from aeon.testing.estimator_checking._yield_forecasting_checks import (
    check_forecaster_overrides_and_tags,
)
from aeon.testing.estimator_checking._yield_segmentation_checks import (
    check_segmenter_base_functionality,
)
from aeon.testing.mock_estimators import (
    MockClassifier,
    MockClassifierParams,
    MockRegressor,
    MockSegmenter,
    MockSegmenterWithScores,
    MockTransductiveCluster,
)
from aeon.testing.mock_estimators._mock_anomaly_detectors import MockAnomalyDetector
from aeon.testing.utils.deep_equals import deep_equals
from aeon.transformations.collection import Normalizer
from aeon.transformations.series.base import (
    BaseSeriesTransformer,
    SeriesInverseTransformerMixin,
)

test_classes = [
    MockClassifier,
    MockRegressor,
    TimeSeriesKMeans,
    MockTransductiveCluster,
    MockSegmenter,
    MockSegmenterWithScores,
    MockAnomalyDetector,
    # MockMultivariateSeriesTransformer,
    Normalizer,
    MockClassifierParams,
]
test_classes = {c.__name__: c for c in test_classes}


@parametrize_with_checks(list(test_classes.values()), use_first_parameter_set=True)
def test_parametrize_with_checks_classes(check):
    """Test parametrize_with_checks with class input."""
    name = (
        _get_check_estimator_ids(check)
        .split("=")[1]
        .split(",")[0]
        .split("(")[0]
        .split(")")[0]
    )
    assert callable(check)
    dict_before = test_classes[name].__dict__.copy()
    dict_before.pop("__slotnames__", None)
    check()
    dict_after = test_classes[name].__dict__.copy()
    dict_after.pop("__slotnames__", None)
    equal, msg = deep_equals(dict_after, dict_before, return_msg=True)
    assert equal, msg


test_instances = [c._create_test_instance() for c in list(test_classes.values())]
test_instances = {c.__class__.__name__: c for c in test_instances}


@parametrize_with_checks(list(test_instances.values()), use_first_parameter_set=True)
def test_parametrize_with_checks_instances(check):
    """Test parametrize_with_checks with estimator instance input."""
    name = (
        _get_check_estimator_ids(check)
        .split("=")[1]
        .split(",")[0]
        .split("(")[0]
        .split(")")[0]
    )
    assert callable(check)
    dict_before = test_instances[name].__dict__.copy()
    check()
    dict_after = test_instances[name].__dict__.copy()
    equal, msg = deep_equals(dict_after, dict_before, return_msg=True)
    assert equal, msg


@pytest.mark.parametrize("estimator_class", list(test_classes.values()))
def test_check_estimator_passed(estimator_class):
    """Test that check_estimator returns only passed tests for examples we know pass."""
    estimator = estimator_class._create_test_instance()

    result_class = check_estimator(estimator_class, verbose=False)
    assert all(x == "PASSED" for x in result_class.values())

    result_instance = check_estimator(estimator, verbose=False)
    assert all(x == "PASSED" for x in result_instance.values())

    # test that no exceptions are raised
    dict_before = estimator_class.__dict__.copy()
    dict_before.pop("__slotnames__", None)
    check_estimator(estimator_class, raise_exceptions=True, verbose=False)
    dict_after = estimator_class.__dict__.copy()
    dict_after.pop("__slotnames__", None)
    equal, msg = deep_equals(dict_after, dict_before, return_msg=True)
    assert equal, msg

    dict_before = estimator.__dict__.copy()
    check_estimator(estimator, raise_exceptions=True, verbose=False)
    dict_after = estimator.__dict__.copy()
    equal, msg = deep_equals(dict_after, dict_before, return_msg=True)
    assert equal, msg


def test_check_estimator_subset_tests():
    """Test that subsetting by tests_to_run and tests_to_exclude works as intended."""
    tests_to_run = [
        "check_get_params",
        "check_set_params",
        "check_inheritance",
    ]
    tests_to_exclude = ["check_set_params"]

    expected_tests = [
        "check_inheritance(estimator_class=MockClassifier)",
        "check_get_params(estimator=MockClassifier())",
    ]

    results = check_estimator(
        MockClassifier,
        verbose=False,
        checks_to_run=tests_to_run,
        checks_to_exclude=tests_to_exclude,
    )
    results_tests = [*results.keys()]

    assert results_tests == expected_tests


def test_inherited_abstract_methods_pass_checks():
    """Test that subclasses inheriting abstract methods pass contract checks."""

    class _ParentDetector(BaseSeriesAnomalyDetector):
        _tags = {"fit_is_empty": False}

        def __init__(self):
            super().__init__(axis=0)

        def _fit(self, X, y=None):
            return self

        def _predict(self, X):
            return X

    class _ChildDetector(_ParentDetector):
        pass

    class _ChildSegmenter(MockSegmenterWithScores):
        pass

    class _ParentForecaster(BaseForecaster):
        _tags = {"fit_is_empty": False}

        def _fit(self, y, exog=None):
            return self

        def _predict(self, y, exog=None):
            return y

    class _ChildForecaster(_ParentForecaster):
        pass

    check_anomaly_detector_overrides_and_tags(_ChildDetector)
    check_segmenter_base_functionality(_ChildSegmenter)
    check_forecaster_overrides_and_tags(_ChildForecaster)


def test_missing_abstract_method_raises_type_error():
    """Test that incomplete estimators cannot be instantiated."""

    class _IncompleteDetector(BaseSeriesAnomalyDetector):
        def __init__(self):
            super().__init__(axis=0)

    class _IncompleteForecaster(BaseForecaster):
        pass

    class _IncompleteSegmenter(BaseSegmenter):
        pass

    class _IncompleteInverseTransformer(
        SeriesInverseTransformerMixin, BaseSeriesTransformer
    ):
        def _transform(self, X, y=None):
            return X

    for cls in (
        _IncompleteDetector,
        _IncompleteForecaster,
        _IncompleteSegmenter,
        _IncompleteInverseTransformer,
    ):
        with pytest.raises(TypeError, match="abstract"):
            cls()
