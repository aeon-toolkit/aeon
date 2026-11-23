"""KNN time series classification.

A KNN classifier which supports time series distance measures.
The class can take callables or uses string references to utilise the numba based
distances in aeon.distances.
"""

__maintainer__ = []
__all__ = ["KNeighborsTimeSeriesClassifier"]

import numbers
from collections.abc import Callable

import numpy as np

from aeon.classification.base import BaseClassifier
from aeon.distances import pairwise_distance
from aeon.utils.validation import check_n_jobs

WEIGHTS_SUPPORTED = ["uniform", "distance"]

# Upper bound on the size of a temporary distance matrix built during prediction.
_CHUNK_MEMORY_BYTES = 256 * 1024 * 1024


def _get_chunk_size(n_queries: int, n_reference: int, n_jobs: int) -> int:
    """Return how many query series to process per ``pairwise_distance`` call.

    The chunk is as large as possible while the ``(chunk, n_reference)`` float64
    distance matrix stays within ``_CHUNK_MEMORY_BYTES``, but never smaller than
    ``n_jobs`` so every thread gets at least one query row. The result is in
    ``[1, n_queries]``.
    """
    if n_queries <= 0:
        return 1
    by_memory = max(1, _CHUNK_MEMORY_BYTES // max(1, n_reference * 8))
    return max(1, min(n_queries, max(n_jobs, by_memory)))


class KNeighborsTimeSeriesClassifier(BaseClassifier):
    """
    K-Nearest Neighbour Time Series Classifier.

    A KNN classifier which supports time series distance measures.
    It determines distance function through string references to numba
    based distances in ``aeon.distances``, and can also be used with callables.

    Parameters
    ----------
    n_neighbors : int, default = 1
        Set ``k`` for knn.
    weights : str or callable, default = 'uniform'
        Mechanism for weighting a vote, one of:

        - ``'uniform'`` : all points in each neighbourhood are weighted equally.
        - ``'distance'`` : weight points by the inverse of their distance, so that
          closer neighbours have greater influence.
        - a callable : a user-defined function which accepts an array of distances
          to the neighbours and returns an array of the same shape containing the
          weights.
    distance : str or callable, default ='dtw'
        Distance measure between time series.
        Distance metric to compute similarity between time series. A ``list`` of valid
        strings for metrics can be found in the documentation for
        :func:``aeon.distances.get_distance_function`` or through calling
        :func:``aeon.distances.get_distance_function_names``. If a
        ``callable`` is passed it must be
        a function that takes two 2d numpy arrays of shape `(n_channels,
        n_timepoints)` as input and returns a ``float``.
    distance_params : dict, default = None
        Dictionary for metric parameters for the case that distance is a ``str``.
    n_jobs : int, default=1
        The number of jobs to run in parallel. If -1, then the number of jobs is set
        to the number of CPU cores. If 1, then the function is executed in a single
        thread. If greater than 1, then the function is executed in parallel.

    Raises
    ------
    ValueError
        If ``weights`` is a string and not one of 'uniform' or 'distance'.
        If ``n_neighbors`` is not positive (must be > 0).
        If ``n_neighbors`` exceeds the number of available training samples.
    TypeError
        If ``n_neighbors`` is not an integer.
        If ``return_distance`` is not a boolean in the ``kneighbors`` method.

    Examples
    --------
    >>> from aeon.datasets import load_unit_test
    >>> from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> classifier = KNeighborsTimeSeriesClassifier(distance="euclidean")
    >>> classifier.fit(X_train, y_train)
    KNeighborsTimeSeriesClassifier(...)
    >>> y_pred = classifier.predict(X_test)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:multithreading": True,
        "X_inner_type": ["np-list", "numpy3D"],
        "algorithm_type": "distance",
    }

    def __init__(
        self,
        distance: str | Callable = "dtw",
        distance_params: dict | None = None,
        n_neighbors: int = 1,
        weights: str | Callable = "uniform",
        n_jobs: int = 1,
    ) -> None:
        self.distance = distance
        self.distance_params = distance_params
        self.n_neighbors = n_neighbors
        self.n_jobs = n_jobs

        self._distance_params = distance_params
        if self._distance_params is None:
            self._distance_params = {}

        if not callable(weights) and weights not in WEIGHTS_SUPPORTED:
            raise ValueError(
                f"Unrecognised kNN weights: {weights}. "
                f"Allowed values are: {WEIGHTS_SUPPORTED}, or a callable. "
            )
        self.weights = weights

        super().__init__()

    def _fit(self, X, y):
        """
        Fit the model using ``X`` as training data and ``y`` as target values.

        Parameters
        ----------
        X : 3D np.ndarray of shape = (n_cases, n_channels, n_timepoints) or list of
        shape [n_cases] of 2D arrays shape (n_channels,n_timepoints_i)
        If the series are all equal length, a ``numpy3D`` will be passed. If unequal,
        a ``list`` of 2D numpy arrays is passed, which may have different lengths.
        y : array-like, shape = (n_cases)
            The class labels.
        """
        self.X_ = X
        _, self.y_ = np.unique(y, return_inverse=True)
        self._n_jobs = check_n_jobs(self.n_jobs)
        return self

    def _predict_proba(self, X):
        """
        Return probability estimates for the provided data.

        Parameters
        ----------
        X : 3D np.ndarray of shape = (n_cases, n_channels, n_timepoints) or list of
        shape[n_cases] of 2D arrays shape (n_channels,n_timepoints_i)
                If the series are all equal length, a ``numpy3D`` will be passed. If
                unequal, a ``list`` of 2D numpy arrays is passed, which may have
                different lengths.

        Returns
        -------
        p : array of shape = (n_cases, n_classes_)
            The class probabilities of the input samples. Classes are ordered
            by lexicographic order.
        """
        # n_jobs may have been changed since fit
        self._n_jobs = check_n_jobs(self.n_jobs)

        # Query in chunks rather than one case at a time, so pairwise_distance can
        # spread the rows of each chunk across threads.
        n_cases = len(X)
        chunk_size = _get_chunk_size(n_cases, len(self.X_), self._n_jobs)

        preds = np.zeros((n_cases, len(self.classes_)))
        for start in range(0, n_cases, chunk_size):
            end = min(start + chunk_size, n_cases)
            chunk_dist, chunk_ind = self.kneighbors(X[start:end])

            for row, (neigh_dist, neigh_ind) in enumerate(zip(chunk_dist, chunk_ind)):
                i = start + row
                if callable(self.weights):
                    weights = self.weights(neigh_dist)
                elif self.weights == "distance":
                    weights = 1 / (neigh_dist + np.finfo(float).eps)
                elif self.weights == "uniform":
                    weights = np.repeat(1.0, len(neigh_ind))
                else:
                    raise Exception(f"Invalid kNN weights: {self.weights}")

                for id, w in zip(neigh_ind, weights):
                    predicted_class = self.y_[id]
                    preds[i, predicted_class] += w

                preds[i] = preds[i] / np.sum(preds[i])

        return preds

    def _predict(self, X):
        """
        Predict the class labels for the provided data.

        Parameters
        ----------
        X : 3D np.ndarray of shape = (n_cases, n_channels, n_timepoints) or list of
        shape[n_cases] of 2D arrays shape (n_channels,n_timepoints_i)
        If the series are all equal length, a ``numpy3D`` will be passed. If unequal,
        a ``list``
        of 2D numpy arrays is passed, which may have different lengths.

        Returns
        -------
        y : array of shape (n_cases)
            Class labels for each data sample.
        """
        return self.classes_[np.argmax(self._predict_proba(X), axis=1)]

    def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
        """Find the K-neighbors of a point.

        Returns indices of and distances to the neighbors of each point.

        Parameters
        ----------
        X : 3D np.ndarray of shape = (n_cases, n_channels, n_timepoints) or list of
        shape [n_cases] of 2D arrays shape (n_channels,n_timepoints_i)
            The query point or points.
            If not provided, neighbors of each indexed point are returned.
            In this case, the query point is not considered its own neighbor.
        n_neighbors : int, default=None
            Number of neighbors required for each sample. The default is the value
            passed to the constructor.
        return_distance : bool, default=True
            Whether or not to return the distances.

        Returns
        -------
        neigh_dist : ndarray of shape (n_queries, n_neighbors)
            Array representing the distances to points, only present if
            return_distance=True.
        neigh_ind : ndarray of shape (n_queries, n_neighbors)
            Indices of the nearest points in the population matrix.
        """
        self._check_is_fitted()

        # Input validation
        if n_neighbors is None:
            n_neighbors = self.n_neighbors
        elif not isinstance(n_neighbors, numbers.Integral):
            raise TypeError(
                f"n_neighbors does not take {type(n_neighbors)} value, enter integer "
                f"value"
            )
        elif n_neighbors <= 0:
            raise ValueError(f"Expected n_neighbors > 0. Got {n_neighbors}")

        if not isinstance(return_distance, bool):
            raise TypeError(
                f"return_distance must be a boolean, got {type(return_distance)}"
            )

        # Preprocess X if provided
        query_is_train = X is None
        if query_is_train:
            X = self.X_
        else:
            X = self._preprocess_collection(X, store_metadata=False)
            self._check_shape(X)

        # Validate n_neighbors against data size
        n_samples_fit = len(self.X_)
        if query_is_train:
            if not (n_neighbors < n_samples_fit):
                raise ValueError(
                    "Expected n_neighbors < n_samples_fit, but "
                    f"n_neighbors = {n_neighbors}, n_samples_fit = {n_samples_fit}, "
                    f"n_samples = {len(X)}"
                )
        else:
            if not (n_neighbors <= n_samples_fit):
                raise ValueError(
                    "Expected n_neighbors <= n_samples_fit, but "
                    f"n_neighbors = {n_neighbors}, n_samples_fit = {n_samples_fit}, "
                    f"n_samples = {len(X)}"
                )

        return self._kneighbors(X, n_neighbors, return_distance, query_is_train)

    def _kneighbors(self, X, n_neighbors, return_distance, query_is_train):
        """Find the K-neighbors of a point.

        Returns indices of and distances to the neighbors of each point.

        Parameters
        ----------
        X : 3D np.ndarray of shape = (n_cases, n_channels, n_timepoints) or list of
        shape [n_cases] of 2D arrays shape (n_channels,n_timepoints_i)
            The query point or points.
        n_neighbors : int
            Number of neighbors required for each sample.
        return_distance : bool
            Whether or not to return the distances.
        query_is_train : bool
            Whether the query points are from the training set.

        Returns
        -------
        neigh_dist : ndarray of shape (n_queries, n_neighbors)
            Array representing the distances to points, only present if
            return_distance=True.
        neigh_ind : ndarray of shape (n_queries, n_neighbors)
            Indices of the nearest points in the population matrix.
        """
        distances = pairwise_distance(
            X,
            None if query_is_train else self.X_,
            method=self.distance,
            n_jobs=self._n_jobs,
            **self._distance_params,
        )

        # If querying the training set, exclude self by setting diag to +inf
        if query_is_train:
            np.fill_diagonal(distances, np.inf)

        k = n_neighbors
        # 1) partial select smallest k
        idx_part = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
        # 2) sort those k by (distance, index)
        row_idx = np.arange(distances.shape[0])[:, None]
        part_d = distances[row_idx, idx_part]
        # argsort by distance, then by index for ties (lexsort uses last key as primary)
        order = np.lexsort((idx_part, part_d), axis=1)
        neigh_ind = idx_part[row_idx, order]

        if return_distance:
            neigh_dist = distances[row_idx, neigh_ind]
            return neigh_dist, neigh_ind
        return neigh_ind

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default") -> dict | list[dict]:
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.

        Returns
        -------
        params : dict or list of dict, default={}
            Parameters to create testing instances of the class.
            Each ``dict`` are parameters to construct an ``interesting`` test instance,
            i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
        """
        return {"distance": "euclidean"}
