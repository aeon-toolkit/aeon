"""Input validation shared by sklearn-type estimators."""

__maintainer__ = []
__all__ = []

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import is_classifier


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
