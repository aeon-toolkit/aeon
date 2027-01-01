"""R-Clustering clusterer.

Pipeline clusterer using random convolutional kernels, PCA and k-means.
"""

__maintainer__ = []
__all__ = ["RClusterer"]

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from aeon.clustering.base import BaseClusterer
from aeon.transformations.collection.convolution_based import MiniRocket
from aeon.utils.validation import check_n_jobs


class _PermutedMiniRocket(MiniRocket):
    """MiniRocket with randomly permuted bias quantiles.

    MiniRocket assigns a low-discrepancy sequence of quantiles to its kernels in a fixed
    order, which makes consecutive features autocorrelated. R-Clustering shuffles the
    quantiles to remove this pattern.
    """

    _permute_quantiles = True


class RClusterer(BaseClusterer):
    """
    R-Clustering clusterer.

    R-Clustering [1]_ clusters time series in three stages:

    1. Extract the proportion of positive values (PPV) of random convolutional kernels
       with MiniRocket. Unlike the original MiniRocket, the quantiles used to choose the
       biases are randomly permuted.
    2. Standardise the features and reduce their dimension with PCA, keeping the
       components that explain at least ``min_explained_variance`` of the variance.
    3. Cluster the principal components with k-means.

    Parameters
    ----------
    n_clusters : int, default=8
        The number of clusters to form.
    n_kernels : int, default=500
        Number of random convolutional kernels, i.e. the number of features before PCA.
        It is rounded down to the nearest multiple of 84, and is at least 84.
    max_dilations_per_kernel : int, default=32
        Maximum number of dilations per kernel.
    min_explained_variance : float, default=0.01
        Minimum ratio of the variance that a principal component has to explain to be
        kept, in the range [0, 1]. At least one component is kept.
    n_init : int, default=10
        Number of times k-means is run with different initial centroids. The run with
        the lowest inertia is used.
    random_state : int, RandomState instance or None, default=None
        If ``int``, seed the random number generator with ``random_state``.
        If ``RandomState`` instance, use it as the random number generator.
        If ``None``, use the global random state.
    n_jobs : int, default=1
        The number of jobs to run in parallel for the kernel transform in both ``fit``
        and ``predict``. ``-1`` means using all processors.

    Attributes
    ----------
    labels_ : np.ndarray of shape (n_cases,)
        Cluster label of each time series in the training data.
    cluster_centers_ : np.ndarray of shape (n_clusters, n_components_)
        Cluster centres in the space of the principal components.
    inertia_ : float
        Sum of squared distances of the training data to their closest cluster centre.
    n_components_ : int
        Number of principal components kept.

    See Also
    --------
    MiniRocket
        The transformer used to extract the features.

    Notes
    -----
    The algorithm was proposed for univariate series. Multivariate series are supported
    through the random channel combinations of MiniRocket, and were not evaluated in
    [1]_.

    The original implementation also shuffles the order of the 84 base kernels. This is
    omitted, since it only changes which kernels use padding.

    References
    ----------
    .. [1] Marco-Blanco, Jorge, and Rubén Cuevas. "Time series clustering with random
       convolutional kernels." Data Mining and Knowledge Discovery 38.4 (2024):
       1862-1888. https://link.springer.com/article/10.1007/s10618-024-01018-x

    Examples
    --------
    >>> from aeon.clustering.feature_based import RClusterer
    >>> from aeon.datasets import load_unit_test
    >>> X, _ = load_unit_test(split="train")
    >>> clst = RClusterer(n_clusters=2, random_state=0)
    >>> clst.fit(X)
    RClusterer(n_clusters=2, random_state=0)
    >>> preds = clst.predict(X)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "feature",
    }

    def __init__(
        self,
        n_clusters=8,
        n_kernels=500,
        max_dilations_per_kernel=32,
        min_explained_variance=0.01,
        n_init=10,
        random_state=None,
        n_jobs=1,
    ):
        self.n_clusters = n_clusters
        self.n_kernels = n_kernels
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.min_explained_variance = min_explained_variance
        self.n_init = n_init
        self.random_state = random_state
        self.n_jobs = n_jobs

        super().__init__()

    def _fit(self, X, y=None):
        """Fit the clusterer on cases X.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The training data.
        y : ignored argument for interface compatibility

        Returns
        -------
        self :
            Reference to self.
        """
        if not 0 <= self.min_explained_variance <= 1:
            raise ValueError(
                "min_explained_variance must be in the range [0, 1], got "
                f"{self.min_explained_variance}"
            )
        self._n_jobs = check_n_jobs(self.n_jobs)
        rng = check_random_state(self.random_state)
        max_seed = np.iinfo(np.int32).max

        self._transformer = _PermutedMiniRocket(
            n_kernels=self.n_kernels,
            max_dilations_per_kernel=self.max_dilations_per_kernel,
            random_state=rng.randint(max_seed),
            n_jobs=self._n_jobs,
        )
        self._scaler = StandardScaler()

        X_t = self._transformer.fit_transform(X)
        X_t = self._scaler.fit_transform(X_t)
        # eigendecomposition of the covariance is faster when there are more cases than
        # features, and its lower accuracy only affects components that are discarded
        n_cases, n_features = X_t.shape
        self._pca = PCA(
            svd_solver="covariance_eigh" if n_cases > n_features else "full"
        )
        self._pca.fit(X_t)
        # the ratios are in descending order
        self.n_components_ = max(
            1,
            np.count_nonzero(
                self._pca.explained_variance_ratio_ >= self.min_explained_variance
            ),
        )

        self._kmeans = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=rng.randint(max_seed),
        )
        self._kmeans.fit(self._project(X_t))

        self.labels_ = self._kmeans.labels_
        self.cluster_centers_ = self._kmeans.cluster_centers_
        self.inertia_ = self._kmeans.inertia_
        return self

    def _predict(self, X) -> np.ndarray:
        """Predict the closest cluster of each case in X.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to make predictions for.

        Returns
        -------
        np.ndarray of shape (n_cases,)
            Predicted cluster labels.
        """
        X_t = self._scaler.transform(self._transformer.transform(X))
        return self._kmeans.predict(self._project(X_t))

    def _project(self, X_t):
        """Project scaled features on to the retained principal components."""
        components = self._pca.components_[: self.n_components_]
        return (X_t - self._pca.mean_) @ components.T

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default={}
            Parameters to create testing instances of the class.
        """
        return {"n_clusters": 2, "n_kernels": 84, "n_init": 1}
