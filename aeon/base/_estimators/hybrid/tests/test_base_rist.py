"""Tests for the RIST estimators."""

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import FunctionTransformer

from aeon.classification.hybrid import RISTClassifier
from aeon.regression.hybrid import RISTRegressor
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.transformations.collection import (
    ARCoefficientTransformer,
    PeriodogramTransformer,
)
from aeon.utils.numba.general import first_order_differences_3d
from aeon.utils.validation._dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies(["statsmodels"], severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_rist_soft_dependencies():
    """Test the RIST class with different soft dependencies."""
    rist = RISTClassifier()
    assert rist.get_tag("python_dependencies") == "statsmodels"

    X, y = make_example_3d_numpy()
    rist.fit(X, y)
    preds = rist.predict(X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] == 10


@pytest.mark.skipif(
    not _check_soft_dependencies(["statsmodels"], severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_rist_estimator_input():
    """Test the RIST class different with estimator input."""
    X, y = make_example_3d_numpy(n_cases=15, n_labels=4)

    rist = RISTClassifier(n_intervals=3, n_shapelets=3, series_transformers=None)
    rist.fit(X, y)
    assert isinstance(rist.estimator_, ExtraTreesClassifier)

    rist = RISTRegressor(n_intervals=3, n_shapelets=3, series_transformers=None)
    rist.fit(X, y)
    assert isinstance(rist.estimator_, ExtraTreesRegressor)

    with pytest.raises(
        ValueError, match="base_estimator must be a scikit-learn BaseEstimator"
    ):
        rist = RISTClassifier(estimator="invalid")
        rist.fit(X, y)

    rist = RISTClassifier(
        estimator=RidgeClassifierCV(),
        n_intervals=3,
        n_shapelets=3,
        series_transformers=None,
    )
    rist.fit(X, y)
    proba = rist.predict_proba(X)

    assert isinstance(proba, np.ndarray)
    assert proba.shape == (15, 4)


@pytest.mark.skipif(
    not _check_soft_dependencies(["statsmodels"], severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_rist_series_transform_input():
    """Test the RIST class series transformer input."""
    X, y = make_example_3d_numpy()

    rist = RISTClassifier(
        n_intervals=3, n_shapelets=3, estimator=ExtraTreesClassifier(n_estimators=10)
    )
    rist.fit(X, y)

    assert len(rist.series_transformers_) == 4
    assert rist.series_transformers_[0] is None
    assert isinstance(rist.series_transformers_[1], FunctionTransformer)
    assert isinstance(rist.series_transformers_[2], PeriodogramTransformer)
    assert isinstance(rist.series_transformers_[3], ARCoefficientTransformer)

    rist = RISTClassifier(
        series_transformers=[
            None,
            FunctionTransformer(func=first_order_differences_3d, validate=False),
        ],
        n_intervals=3,
        n_shapelets=3,
        estimator=ExtraTreesClassifier(n_estimators=10),
    )
    rist.fit(X, y)

    assert len(rist.series_transformers_) == 2
    assert rist.series_transformers_[0] is None
    assert isinstance(rist.series_transformers_[1], FunctionTransformer)

    rist = RISTClassifier(
        series_transformers=None,
        n_intervals=3,
        n_shapelets=3,
        estimator=ExtraTreesClassifier(n_estimators=10),
    )
    rist.fit(X, y)

    assert rist.series_transformers_ == [None]


@pytest.mark.skipif(
    not _check_soft_dependencies(["statsmodels"], severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_rist_n_interval_and_n_shapelet_lambda():
    """Test the RIST lambda input for n_intervals and n_shapelets."""
    X, y = make_example_3d_numpy()

    rist = RISTClassifier(
        n_intervals=lambda X: len(X),
        n_shapelets=lambda X: len(X),
        series_transformers=[
            None,
            FunctionTransformer(func=first_order_differences_3d, validate=False),
        ],
        estimator=ExtraTreesClassifier(n_estimators=10),
    )
    rist.fit(X, y)
    preds = rist.predict(X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] == 10


@pytest.mark.skipif(
    not _check_soft_dependencies(["statsmodels"], severity="none"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("rist", [RISTClassifier, RISTRegressor])
@pytest.mark.parametrize("replace_nan", [0, "nan"])
def test_rist_float32_overflow(rist, replace_nan):
    """Test RIST with features that are finite in float64 but overflow float32.

    The extra trees estimator casts its input to float32. Large but finite series
    values give features such as the Catch22 mean of cubed differences that
    overflow this cast, which raised a ValueError in fit and predict.
    """
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=0)
    X_large = X * 1e13

    # overflow in fit
    est = rist(
        n_intervals=5,
        n_shapelets=5,
        series_transformers=None,
        replace_nan=replace_nan,
        random_state=0,
    )
    est.fit(X_large, y)
    assert est.predict(X_large).shape == (10,)

    # overflow in predict only
    est.fit(X, y)
    assert est.predict(X_large).shape == (10,)


@pytest.mark.skipif(
    not _check_soft_dependencies(["statsmodels"], severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_rist_replace_nan_errors():
    """Test that float32 overflow is not hidden when it is not replaced by a number.

    Without replacement the extra trees raise on values too large for float32, and
    an estimator without missing value support raises on NaN.
    """
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=30, random_state=0)
    params = {"n_intervals": 5, "n_shapelets": 5, "series_transformers": None}

    with pytest.raises(ValueError, match="too large for dtype"):
        RISTClassifier(replace_nan=None, **params).fit(X * 1e13, y)

    rist = RISTClassifier(estimator=RidgeClassifierCV(), replace_nan="nan", **params)
    with pytest.raises(ValueError, match="NaN"):
        rist.fit(X * 1e13, y)

    with pytest.raises(ValueError, match="replace_nan must be"):
        RISTClassifier(replace_nan="zero", **params).fit(X, y)
