"""Sklearn related typing and inheritance checking utility."""

__maintainer__ = []
__all__ = [
    "is_sklearn_estimator",
    "sklearn_estimator_identifier",
    "is_sklearn_transformer",
    "is_sklearn_classifier",
    "is_sklearn_regressor",
    "is_sklearn_clusterer",
]

from inspect import isclass

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    RegressorMixin,
    TransformerMixin,
    is_classifier,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from aeon.base import BaseAeonEstimator


def is_sklearn_estimator(obj):
    """Check whether obj is an sklearn estimator.

    Parameters
    ----------
    obj : any class or object

    Returns
    -------
    is_sklearn_est : bool, whether obj is an sklearn estimator (class or instance)
    """
    if not isclass(obj):
        obj = type(obj)

    is_in_sklearn = issubclass(obj, BaseEstimator)
    is_in_aeon = issubclass(obj, BaseAeonEstimator)

    is_sklearn_est = is_in_sklearn and not is_in_aeon
    return is_sklearn_est


mixin_to_identifier = {
    ClassifierMixin: "classifier",
    ClusterMixin: "clusterer",
    RegressorMixin: "regressor",
    TransformerMixin: "transformer",
}


def sklearn_estimator_identifier(obj, var_name="obj"):
    """Return sklearn identifier.

    Parameters
    ----------
    obj : any class or object
    var_name : str, optional, default = "obj"
        name of variable (obj) to display in error message

    Returns
    -------
    str, the sklearn identifier of obj, inferred from inheritance tree, one of
        "classifier" - supervised classifier
        "clusterer" - unsupervised clusterer
        "regressor" - supervised regressor
        "transformer" - transformer (pipeline element, feature extractor, unsupervised)
        "estimator" - sklearn estimator of indeterminate type

    Raises
    ------
    TypeError if obj is not an sklearn estimator, according to is_sklearn_estimator
    """
    if not is_sklearn_estimator(obj):
        raise TypeError(f"{var_name} is not an sklearn estimator, has type {type(obj)}")
    # an object that inherits a sklearn mixin has a definite type and is not unwrapped,
    # e.g. SelectFromModel has an ``estimator`` attribute but is a transformer
    own_class = obj if isclass(obj) else type(obj)
    for mx, identifier in mixin_to_identifier.items():
        if issubclass(own_class, mx):
            return identifier
    # deal with sklearn pipelines: type is determined by the last element
    if isinstance(obj, Pipeline) or hasattr(obj, "steps"):
        obj = obj.steps[-1][1]
    # deal with generic composites: type is type of wrapped "estimator"
    if isinstance(obj, (GridSearchCV, RandomizedSearchCV)) or hasattr(obj, "estimator"):
        obj = obj.estimator

    # first check whether obj class inherits from sklearn mixins
    sklearn_mixins = tuple(mixin_to_identifier.keys())

    if not isclass(obj):
        obj_class = type(obj)
    else:
        obj_class = obj
    if issubclass(obj_class, sklearn_mixins):
        for mx in sklearn_mixins:
            if issubclass(obj_class, mx):
                return mixin_to_identifier[mx]

    # fallback - estimator of indeterminate type
    return "estimator"


def is_sklearn_transformer(obj):
    """Check whether obj is an sklearn transformer.

    Parameters
    ----------
    obj : any object

    Returns
    -------
    bool, whether obj is an sklearn transformer
    """
    return (
        is_sklearn_estimator(obj) and sklearn_estimator_identifier(obj) == "transformer"
    )


def is_sklearn_classifier(obj):
    """Check whether obj is an sklearn classifier.

    Parameters
    ----------
    obj : any object

    Returns
    -------
    bool, whether obj is an sklearn classifier
    """
    return (
        is_sklearn_estimator(obj) and sklearn_estimator_identifier(obj) == "classifier"
    )


def is_sklearn_regressor(obj):
    """Check whether obj is an sklearn regressor.

    Parameters
    ----------
    obj : any object

    Returns
    -------
    bool, whether obj is an sklearn regressor
    """
    return (
        is_sklearn_estimator(obj) and sklearn_estimator_identifier(obj) == "regressor"
    )


def is_sklearn_clusterer(obj):
    """Check whether obj is an sklearn clusterer.

    Parameters
    ----------
    obj : any object

    Returns
    -------
    bool, whether obj is an sklearn clusterer
    """
    return (
        is_sklearn_estimator(obj) and sklearn_estimator_identifier(obj) == "clusterer"
    )


def _resolve_balanced_class_weight(class_weight, y):
    """Translate ``class_weight="balanced"`` into equivalent sample weights.

    scikit-learn 1.9 coerces string class labels that parse as integers when it
    builds the ``"balanced"`` weight dictionary, so the dictionary no longer
    matches the actual classes and ``fit`` raises ``ValueError: The classes,
    [1, 2], are not in class_weight``. This affects the ``"1"``/``"2"`` labels
    used by many of the UCR/UEA datasets. Computing the equivalent sample
    weights up front bypasses the faulty lookup.

    Reported upstream as
    https://github.com/scikit-learn/scikit-learn/issues/34883

    Only ``"balanced"`` is translated. ``"balanced_subsample"`` reweights within
    each bootstrap sample and has no ``sample_weight`` equivalent, so it is
    passed through unchanged.

    Parameters
    ----------
    class_weight : str, dict, list of dict or None
        The ``class_weight`` value requested by the user.
    y : 1D np.ndarray of shape (n_cases)
        The class labels being fitted.

    Returns
    -------
    class_weight : str, dict, list of dict or None
        The value to pass to the estimator constructor.
    fit_kwargs : dict
        Extra keyword arguments to pass to the estimator's ``fit`` method.
    """
    if isinstance(class_weight, str) and class_weight == "balanced":
        return None, {"sample_weight": compute_sample_weight("balanced", y)}
    return class_weight, {}


def _replace_float32_nonfinite(X, value):
    """Replace values in X that are not finite after a cast to float32, in place.

    scikit-learn trees cast their input to float32, so finite float64 values above
    the float32 maximum are treated as infinite.

    Parameters
    ----------
    X : np.ndarray
        Float feature array.
    value : float
        The value to replace NaN and infinite values with.
    """
    with np.errstate(over="ignore"):
        nonfinite = ~np.isfinite(X.astype(np.float32))
    X[nonfinite] = value
    return X


def _reset_sklearn_estimator(estimator):
    """Return the estimator to its post-init state, keeping its parameters.

    Parameters
    ----------
    estimator : sklearn BaseEstimator
        The estimator to reset, modified in place.
    """
    # attributes scikit-learn sets on estimators outside of fit
    keep = {"_metadata_request", "_parent_callback_ctx"}
    params = estimator.get_params(deep=False)

    for attr in set(vars(estimator)) - keep:
        delattr(estimator, attr)

    estimator.__init__(**params)


def _check_sklearn_X(estimator, X):
    """Convert X to a 2D numpy array, squeezing univariate 3D collections.

    Sparse input is returned unchanged, so that ``validate_data`` can reject it.

    Parameters
    ----------
    estimator : sklearn BaseEstimator
        The estimator validating the input, used in the error message.
    X : array-like
        The input data.

    Returns
    -------
    X : np.ndarray or sparse matrix
        The input as a 2D numpy array, or the unchanged sparse input.

    Raises
    ------
    ValueError
        If X cannot be converted to a numpy array, or is a multivariate 3D or
        higher dimensional array.
    """
    if issparse(X):
        return X

    task = "classifier" if is_classifier(estimator) else "regressor"
    msg = (
        f"{estimator.__class__.__name__} is not a time series {task}. "
        "A valid sklearn input such as a 2d numpy array is required. "
        "Sparse input formats are currently not supported."
    )
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()
    else:
        try:
            X = np.array(X)
        except Exception:
            raise ValueError(msg)

    if isinstance(X, np.ndarray) and len(X.shape) == 3 and X.shape[1] == 1:
        X = np.reshape(X, (X.shape[0], -1))
    elif not isinstance(X, np.ndarray) or len(X.shape) > 2:
        raise ValueError(msg)

    return X
