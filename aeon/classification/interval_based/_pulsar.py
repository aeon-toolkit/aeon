"""PULSAR interval-based classifier."""

__maintainer__ = []
__all__ = ["PULSARClassifier"]

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from aeon.classification import BaseClassifier
from aeon.transformations.collection.interval_based import PULSARTransformer
from aeon.utils.validation import check_n_jobs


class PULSARClassifier(BaseClassifier):
    """PULSAR interval-based classifier.

    Pooled mUlti-scaLe Summaries from rAndomized inteRvals (PULSAR) [1]_ extracts
    higher-order interval features with :class:`PULSARTransformer` and averages the
    calibrated class probabilities of an extra trees ensemble and a ridge
    classifier trained on the standardised features.

    Each base classifier is calibrated with sigmoid (Platt) scaling, using
    ``min(5, smallest class count)`` fold cross-validation. When the smallest
    class has fewer than 5 cases, the base classifier is fitted on all training
    cases and calibrated on the same cases, as in the original implementation.

    Parameters
    ----------
    representations : list of str or None, default=None
        Series representations to extract features from, any of ``"original"``,
        ``"derivative"``, ``"periodogram"`` and ``"autoregressive"``. If None, all
        four are used.
    interval_lengths : list of int or None, default=None
        Lengths of the intervals, each at least 2. If None, ``[7, 9, 11]`` is used.
    max_dilation : int or None, default=16
        Largest dilation used. If None, only the series length bounds the dilation.
    local_statistics : list of str or None, default=None
        Statistics computed on each interval. If None, all seven of
        :class:`PULSARTransformer` are used.
    pooling_operators : list of str or None, default=None
        Operators used to summarise the local statistic sequences. If None, all
        nine of :class:`PULSARTransformer` are used.
    depth : int, default=4
        Number of levels of the hierarchical partitioning.
    n_pooling_operators : int, default=6
        Number of pooling operators drawn at random for each partition of the
        levels finer than 0.
    selection_ratio : float, default=0.4
        Fraction of the candidate features kept by the Fisher score selection.
    quantile_method : {"exact", "histogram"}, default="exact"
        How medians and interquartile ranges are computed: exactly, or with the
        64 bin histogram approximation of the original implementation.
    estimators : {"both", "extra_trees", "ridge"}, default="both"
        The base classifiers to ensemble.
    n_estimators : int, default=50
        Number of trees of the extra trees ensemble.
    max_features : int, float or {"sqrt", "log2"}, default=0.1
        Number of features considered at each split of the extra trees.
    random_state : None, int or instance of RandomState, default=None
        Seed or RandomState object used for random number generation.
        If random_state is None, use the RandomState singleton used by np.random.
        If random_state is an int, use a new RandomState instance seeded with seed.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both `fit` and `predict`.
        ``-1`` means using all processors.

    Attributes
    ----------
    transformer_ : PULSARTransformer
        The fitted transformer.
    scaler_ : StandardScaler
        The scaler fitted on the transformed training data.
    estimators_ : list of CalibratedClassifierCV
        The fitted calibrated base classifiers.

    See Also
    --------
    PULSARTransformer

    Notes
    -----
    Original code: https://github.com/stevcabello/PULSAR

    References
    ----------
    .. [1] Cabello, N. and Kulik, L., 2025. PULSAR: Advancing Interval-Based Time
        Series Classification to State-of-the-Art Performance. IEEE International
        Conference on Data Mining (ICDM).

    Examples
    --------
    >>> from aeon.classification.interval_based import PULSARClassifier
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(n_cases=10, n_channels=1, n_timepoints=30,
    ...                              return_y=True, random_state=0)
    >>> clf = PULSARClassifier(n_estimators=10, random_state=0)
    >>> clf.fit(X, y)
    PULSARClassifier(n_estimators=10, random_state=0)
    >>> clf.predict(X).shape
    (10,)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "interval",
        "python_dependencies": "statsmodels",
    }

    def __init__(
        self,
        representations=None,
        interval_lengths=None,
        max_dilation=16,
        local_statistics=None,
        pooling_operators=None,
        depth=4,
        n_pooling_operators=6,
        selection_ratio=0.4,
        quantile_method="exact",
        estimators="both",
        n_estimators=50,
        max_features=0.1,
        random_state=None,
        n_jobs=1,
    ):
        self.representations = representations
        self.interval_lengths = interval_lengths
        self.max_dilation = max_dilation
        self.local_statistics = local_statistics
        self.pooling_operators = pooling_operators
        self.depth = depth
        self.n_pooling_operators = n_pooling_operators
        self.selection_ratio = selection_ratio
        self.quantile_method = quantile_method
        self.estimators = estimators
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

        super().__init__()

    def _fit(self, X, y):
        """Fit the classifier to training data.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The training data.
        y : 1D np.ndarray of shape (n_cases)
            The class labels.

        Returns
        -------
        self :
            Reference to self.
        """
        if self.estimators not in ("both", "extra_trees", "ridge"):
            raise ValueError(
                'estimators must be "both", "extra_trees" or "ridge", got '
                f"{self.estimators!r}."
            )
        n_jobs = check_n_jobs(self.n_jobs)

        self.transformer_ = PULSARTransformer(
            representations=self.representations,
            interval_lengths=self.interval_lengths,
            max_dilation=self.max_dilation,
            local_statistics=self.local_statistics,
            pooling_operators=self.pooling_operators,
            depth=self.depth,
            n_pooling_operators=self.n_pooling_operators,
            selection_ratio=self.selection_ratio,
            quantile_method=self.quantile_method,
            random_state=self.random_state,
            n_jobs=n_jobs,
        )
        Xt = self.transformer_.fit_transform(X, y)
        self.scaler_ = StandardScaler()
        Xt = self.scaler_.fit_transform(Xt)

        base_estimators = []
        if self.estimators in ("both", "extra_trees"):
            base_estimators.append(
                ExtraTreesClassifier(
                    n_estimators=self.n_estimators,
                    criterion="entropy",
                    max_features=self.max_features,
                    random_state=self.random_state,
                    n_jobs=n_jobs,
                )
            )
        if self.estimators in ("both", "ridge"):
            base_estimators.append(RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))

        cv = min(5, int(np.unique(y, return_counts=True)[1].min()))
        self.estimators_ = []
        for estimator in base_estimators:
            if cv < 5:
                estimator.fit(Xt, y)
                calibrated = CalibratedClassifierCV(
                    FrozenEstimator(estimator), method="sigmoid"
                )
            else:
                calibrated = CalibratedClassifierCV(estimator, method="sigmoid", cv=cv)
            self.estimators_.append(calibrated.fit(Xt, y))

        return self

    def _predict(self, X):
        """Predict class labels for the cases in X.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to predict.

        Returns
        -------
        y : 1D np.ndarray of shape (n_cases)
            Predicted class labels.
        """
        return self.classes_[np.argmax(self._predict_proba(X), axis=1)]

    def _predict_proba(self, X):
        """Predict class probabilities for the cases in X.

        Parameters
        ----------
        X : 3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to predict.

        Returns
        -------
        y : 2D np.ndarray of shape (n_cases, n_classes)
            Predicted probabilities, using the ordering in ``classes_``.
        """
        Xt = self.scaler_.transform(self.transformer_.transform(X))
        return np.mean([e.predict_proba(Xt) for e in self.estimators_], axis=0)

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
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class.
        """
        return {
            "interval_lengths": [3, 5],
            "max_dilation": 2,
            "depth": 2,
            "representations": ["original", "derivative"],
            "n_estimators": 5,
            "random_state": 0,
        }
