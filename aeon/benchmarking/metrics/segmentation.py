"""
Metrics for evaluating performance of segmentation estimators.

Metrics are suitable for comparing predicted change point sets
against true change points and quantify the error.
"""

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import directed_hausdorff
from sklearn.utils import check_array

__maintainer__ = []
__all__ = ["count_error", "hausdorff_error", "prediction_ratio"]


def _check_change_points(change_points: npt.ArrayLike) -> np.ndarray:
    """Validate a set of change points, allowing it to be empty.

    ``check_array`` only rejects scalar input while checking the minimum number
    of samples, so with ``ensure_min_samples=0`` scalars must be rejected here.
    """
    change_points = check_array(change_points, ensure_2d=False, ensure_min_samples=0)
    if change_points.ndim == 0:
        raise TypeError(
            "Change points should have at least 1 dimension, got scalar "
            f"{change_points!r} instead."
        )
    return change_points


def count_error(
    true_change_points: npt.ArrayLike, pred_change_points: npt.ArrayLike
) -> float:
    """
    Error counting the difference in the number of change points.

    Either set of change points may be empty, for example when a segmenter
    finds no change points. The error is then the number of change points in
    the other set, and 0 when both sets are empty.

    Parameters
    ----------
    true_change_points: array_like
        Integer indices (positions) of true change points. May be empty.
    pred_change_points: array_like
        Integer indices (positions) of predicted change points. May be empty.

    Returns
    -------
        count_error

    Raises
    ------
    TypeError
        If either input is a scalar rather than a set of change points.
    """
    true_change_points = _check_change_points(true_change_points)
    pred_change_points = _check_change_points(pred_change_points)
    return abs(true_change_points.size - pred_change_points.size)


def hausdorff_error(
    true_change_points: npt.ArrayLike,
    pred_change_points: npt.ArrayLike,
    symmetric: bool = True,
    seed: int = 0,
) -> float:
    """
    Compute the Hausdorff distance between two sets of change points.

    .. seealso::

       This function wraps :py:func:``scipy.spatial.distance.directed_hausdorff``

    Parameters
    ----------
    true_change_points: array_like
        Integer indices (positions) of true change points
    pred_change_points: array_like
        Integer indices (positions) of predicted change points
    symmetric: bool
        If ``True`` symmetric Hausdorff distance will be used
    seed: int, default=0
        Local numpy.random.RandomState seed. Default is 0, a random
        shuffling of u and v that guarantees reproducibility.

    Returns
    -------
        Hausdorff error.
    """
    a = np.array(true_change_points).reshape(-1, 1)
    b = np.array(pred_change_points).reshape(-1, 1)

    d = directed_hausdorff(a, b)[0]

    if symmetric:
        d = max(d, directed_hausdorff(b, a)[0])

    return d


def prediction_ratio(
    true_change_points: npt.ArrayLike, pred_change_points: npt.ArrayLike
) -> float:
    """
    Prediction ratio is the ratio of number of predicted to true change points.

    The predicted change points may be empty, for example when a segmenter
    finds no change points, in which case the ratio is 0. The ratio is
    undefined when there are no true change points, so an empty set of true
    change points raises a ``ValueError``.

    Parameters
    ----------
    true_change_points: array_like
        Integer indices (positions) of true change points. Must not be empty.
    pred_change_points: array_like
        Integer indices (positions) of predicted change points. May be empty.

    Returns
    -------
        prediction_ratio

    Raises
    ------
    ValueError
        If ``true_change_points`` is empty.
    TypeError
        If either input is a scalar rather than a set of change points.
    """
    true_change_points = _check_change_points(true_change_points)
    pred_change_points = _check_change_points(pred_change_points)
    if true_change_points.size == 0:
        raise ValueError(
            "prediction_ratio is undefined when there are no true change points."
        )
    return pred_change_points.size / true_change_points.size
