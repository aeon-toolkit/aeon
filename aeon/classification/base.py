"""
Abstract base class for time series classifiers.

    class name: BaseClassifier

Defining methods:
    fitting         - fit(self, X, y)
    predicting      - predict(self, X)
                    - predict_proba(self, X)

Inherited inspection methods:
    hyper-parameter inspection  - get_params()
    fitted parameter inspection - get_fitted_params()

State:
    fitted model/strategy   - by convention, any attributes ending in "_"
    fitted state flag       - is_fitted (attribute)
    fitted state inspection - _check_is_fitted()
"""

__maintainer__ = ["TonyBagnall", "MatthewMiddlehurst"]
__all__ = ["BaseClassifier"]

from abc import abstractmethod
from typing import final

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import get_scorer, get_scorer_names
from sklearn.model_selection import cross_val_predict

from aeon.base import BaseCollectionEstimator
from aeon.base._base import _clone_estimator
from aeon.utils.decorators.method_timer import method_timer
from aeon.utils.validation.collection import get_n_cases
from aeon.utils.validation.labels import check_classification_y


class BaseClassifier(ClassifierMixin, BaseCollectionEstimator):
    """
    Abstract base class for time series classifiers.

    The base classifier specifies the methods and method signatures that all
    classifiers have to implement. Attributes with an underscore suffix are set in the
    method fit.

    Attributes
    ----------
    classes_ : np.ndarray
        Class labels, either integers or strings.
    n_classes_ : int
        Number of classes (length of ``classes_``).
    _class_dictionary : dict
        Mapping of classes_ onto integers ``0 ... n_classes_-1``.
    """

    _tags = {
        "fit_is_empty": False,
        "capability:train_estimate": False,
        "capability:contractable": False,
    }

    @abstractmethod
    def __init__(self):
        self.classes_ = []  # classes seen in y, unique labels
        self.n_classes_ = -1  # number of unique classes in y
        self._class_dictionary = {}

        super().__init__()

    @final
    @method_timer("fit_time_millis_", overwrite=False, remove_on_start=True)
    def fit(self, X, y) -> BaseCollectionEstimator:
        """Fit time series classifier to training data.

        Parameters
        ----------
        X : np.ndarray or list
            Input data, any number of channels, equal length series of shape ``(
            n_cases, n_channels, n_timepoints)``
            or 2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
            or list of numpy arrays (any number of channels, unequal length series)
            of shape ``[n_cases]``, 2D np.array ``(n_channels, n_timepoints_i)``,
            where ``n_timepoints_i`` is length of series ``i``. Other types are
            allowed and converted into one of the above.

            Different estimators have different capabilities to handle different
            types of input. If ``self.get_tag("capability:multivariate")`` is False,
            they cannot handle multivariate series, so either ``n_channels == 1`` is
            true or X is 2D of shape ``(n_cases, n_timepoints)``. If ``self.get_tag(
            "capability:unequal_length")`` is False, they cannot handle unequal
            length input. In both situations, a ``ValueError`` is raised if X has a
            characteristic that the estimator does not have the capability for is
            passed.
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.

        Returns
        -------
        self : BaseClassifier
            Reference to self.

        Raises
        ------
        ValueError
            If ``X`` has multivariate series but the estimator does not have
            ``capability:multivariate`` tag set to True.
        ValueError
            If ``X`` has unequal length series but the estimator does not have
            ``capability:unequal_length`` tag set to True.
        TypeError
            If ``y`` is a ``pd.DataFrame`` with more than one column.

        Notes
        -----
        Changes state by creating a fitted model that updates attributes
        ending in "_" and sets is_fitted flag to True.
        """
        X, y = self._fit_setup(X, y)

        self._fit(X, y)

        self._fit_complete()
        return self

    @final
    def resume_fit(self, X, y):
        """Continue fitting from a checkpoint or an already fitted estimator.

        Parameters
        ----------
        X : np.ndarray or list
            Original training data, in the same order and with the same values
            and dtypes after aeon's normal input conversion.
        y : np.ndarray
            Original training labels in the same order.

        Returns
        -------
        self : BaseClassifier
            The fitted classifier.

        Notes
        -----
        Requires ``capability:checkpointing=True`` and continuation state, which
        is preserved. Model-building parameters must match the original fit;
        allowed runtime changes are documented by each classifier. Any time
        contract covers total training time across calls, so resuming continues
        spending the budget rather than starting a new one.
        """
        X, y = self._resume_setup(X, y)
        self._resume_fit(X, y)
        self._fit_complete()
        return self

    def _resume_setup(self, X, y, *, return_train_estimates=False):
        """Validate a resume call and return the converted data."""
        if not self.get_tag("capability:checkpointing"):
            raise NotImplementedError("This classifier does not support checkpointing.")
        if return_train_estimates and self._resume_fit_predict_proba is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not keep train estimates across a resume."
            )
        X = self._preprocess_collection(X, store_metadata=False)
        y = self._check_y(y, get_n_cases(X), update_classes=False)
        self._validate_checkpoint(X, y)
        self._validate_resume_fit(X, y)
        if return_train_estimates:
            self._validate_resume_fit_predict_proba(X, y)
        self._start_checkpoint_timer()
        self.is_fitted = False
        return X, y

    def _validate_resume_fit(self, X, y):
        """Validate continuation parameters without changing fitted state."""

    def _resume_fit(self, X, y):
        """Continue algorithm-specific training from stored state."""
        raise NotImplementedError(
            "Checkpointable classifiers must implement _resume_fit."
        )

    @final
    def resume_fit_predict_proba(self, X, y) -> np.ndarray:
        """Continue fitting and return the train estimates of ``fit_predict_proba``.

        The counterpart of ``resume_fit`` for a fit begun with
        ``fit_predict_proba`` or ``fit_predict``: it continues from saved state
        and returns the train probability estimates an uninterrupted
        ``fit_predict_proba`` would have returned.

        Parameters
        ----------
        X : np.ndarray or list
            Original training data, in the same order and with the same values
            and dtypes after aeon's normal input conversion.
        y : np.ndarray
            Original training labels in the same order.

        Returns
        -------
        probabilities : np.ndarray
            2D array of shape ``(n_cases, n_classes)``, train probability
            estimates for the cases in X.

        Notes
        -----
        Requires ``capability:checkpointing=True`` and continuation state from a
        fit begun with ``fit_predict_proba`` or ``fit_predict``. Raises
        ``NotImplementedError`` for classifiers that do not keep train estimates
        across a resume, and ``ValueError`` if the fit began with ``fit``.
        """
        X, y = self._resume_setup(X, y, return_train_estimates=True)
        probabilities = self._resume_fit_predict_proba(X, y)
        self._fit_complete()
        return probabilities

    def _validate_resume_fit_predict_proba(self, X, y):
        """Check that the original fit retained the required train estimates."""

    _resume_fit_predict_proba = None

    @final
    def predict(self, X) -> np.ndarray:
        """Predicts class labels for time series in X.

        Parameters
        ----------
        X : np.ndarray or list
            Input data, any number of channels, equal length series of shape ``(
            n_cases, n_channels, n_timepoints)``
            or 2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
            or list of numpy arrays (any number of channels, unequal length series)
            of shape ``[n_cases]``, 2D np.array ``(n_channels, n_timepoints_i)``,
            where ``n_timepoints_i`` is length of series ``i``
            other types are allowed and converted into one of the above.

            Different estimators have different capabilities to handle different
            types of input. If ``self.get_tag("capability:multivariate")`` is False,
            they cannot handle multivariate series, so either ``n_channels == 1`` is
            true or X is 2D of shape ``(n_cases, n_timepoints)``. If ``self.get_tag(
            "capability:unequal_length")`` is False, they cannot handle unequal
            length input. In both situations, a ``ValueError`` is raised if X has a
            characteristic that the estimator does not have the capability for is
            passed.

        Returns
        -------
        predictions : np.ndarray
            1D np.array of float, of shape (n_cases) - predicted class labels
            indices correspond to instance indices in X

        Raises
        ------
        ValueError
            If ``X`` has multivariate series but the estimator does not have
            ``capability:multivariate`` tag set to True.
        ValueError
            If ``X`` has unequal length series but the estimator does not have
            ``capability:unequal_length`` tag set to True.
        ValueError
            If the time series length of ``X`` does not match the length seen
            during fit.
        ValueError
            If the number of channels in ``X`` does not match the number of
            channels seen during fit (for multivariate estimators).
        NotFittedError
            If the classifier has not been fitted yet (``fit`` not called).
        """
        self._check_is_fitted()

        X = self._preprocess_collection(X, store_metadata=False)
        # Check if X is equal length but that is different to the length seen in fit
        self._check_shape(X)
        return self._predict(X)

    @final
    def predict_proba(self, X) -> np.ndarray:
        """Predicts class label probabilities for time series in X.

        Parameters
        ----------
        X : np.ndarray or list
            Input data, any number of channels, equal length series of shape ``(
            n_cases, n_channels, n_timepoints)``
            or 2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
            or list of numpy arrays (any number of channels, unequal length series)
            of shape ``[n_cases]``, 2D np.array ``(n_channels, n_timepoints_i)``,
            where ``n_timepoints_i`` is length of series ``i``. other types are
            allowed and converted into one of the above.

            Different estimators have different capabilities to handle different
            types of input. If ``self.get_tag("capability:multivariate")`` is False,
            they cannot handle multivariate series, so either ``n_channels == 1`` is
            true or X is 2D of shape ``(n_cases, n_timepoints)``. If ``self.get_tag(
            "capability:unequal_length")`` is False, they cannot handle unequal
            length input. In both situations, a ``ValueError`` is raised if X has a
            characteristic that the estimator does not have the capability for is
            passed.

        Returns
        -------
        probabilities : np.ndarray
            2D array of shape ``(n_cases, n_classes)`` - predicted class probabilities
            First dimension indices correspond to instance indices in X,
            second dimension indices correspond to class labels, (i, j)-th entry is
            estimated probability that i-th instance is of class j

        Raises
        ------
        ValueError
            If ``X`` has multivariate series but the estimator does not have
            ``capability:multivariate`` tag set to True.
        ValueError
            If ``X`` has unequal length series but the estimator does not have
            ``capability:unequal_length`` tag set to True.
        ValueError
            If the time series length of ``X`` does not match the length seen
            during fit.
        ValueError
            If the number of channels in ``X`` does not match the number of
            channels seen during fit (for multivariate estimators).
        NotFittedError
            If the classifier has not been fitted yet (``fit`` not called).
        """
        self._check_is_fitted()

        X = self._preprocess_collection(X, store_metadata=False)
        self._check_shape(X)
        return self._predict_proba(X)

    @final
    def fit_predict(self, X, y, **kwargs) -> np.ndarray:
        """Fits the classifier and predicts class labels for X.

        fit_predict produces prediction estimates using just the train data.
        By default, this is through 10x cross validation, although some estimators may
        utilise specialist techniques such as out-of-bag estimates or leave-one-out
        cross-validation.

        Classifiers which override _fit_predict will have the
        ``capability:train_estimate`` tag set to True.

        Generally, this will not be the same as fitting on the whole train data
        then making train predictions. To do this, you should call fit(X,y).predict(X)

        Parameters
        ----------
        X : np.ndarray or list
            Input data, any number of channels, equal length series of shape ``(
            n_cases, n_channels, n_timepoints)``
            or 2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
            or list of numpy arrays (any number of channels, unequal length series)
            of shape ``[n_cases]``, 2D np.array ``(n_channels, n_timepoints_i)``,
            where ``n_timepoints_i`` is length of series ``i``. other types are
            allowed and converted into one of the above.

            Different estimators have different capabilities to handle different
            types of input. If ``self.get_tag("capability:multivariate")`` is False,
            they cannot handle multivariate series, so either ``n_channels == 1`` is
            true or X is 2D of shape ``(n_cases, n_timepoints)``. If ``self.get_tag(
            "capability:unequal_length")`` is False, they cannot handle unequal
            length input. In both situations, a ``ValueError`` is raised if X has a
            characteristic that the estimator does not have the capability for is
            passed.
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.
        kwargs : dict
            key word arguments to configure the default cross validation if the base
            class default fit_predict is used (i.e. if function ``_fit_predict`` is
            not overridden. If ``_fit_predict`` is overridden, kwargs may not
            function as expected. If ``_fit_predict`` is not overridden, valid input is
            ``cv_size`` integer, which is the number of cross validation folds to use to
            estimate train data. If ``cv_size`` is not passed, the default is 10.
            If ``cv_size`` is greater than the minimum number of samples in any
            class, it is set to this minimum.

        Returns
        -------
        predictions : np.ndarray
            shape ``[n_cases]`` - predicted class labels indices correspond to
            instance indices in

        Raises
        ------
        ValueError
            If ``X`` has multivariate series but the estimator does not have
            ``capability:multivariate`` tag set to True.
        ValueError
            If ``X`` has unequal length series but the estimator does not have
            ``capability:unequal_length`` tag set to True.
        ValueError
            If ``cv_size`` is not an integer greater than 0.
        ValueError
            If all classes have fewer than 2 samples, making cross-validation
            impossible.
        """
        X, y = self._fit_setup(X, y)

        y_pred = self._fit_predict(X, y, **kwargs)

        self._fit_complete()
        return y_pred

    @final
    def fit_predict_proba(self, X, y, **kwargs) -> np.ndarray:
        """Fits the classifier and predicts class label probabilities for X.

        fit_predict_proba produces probability estimates using just the train data.
        By default, this is through 10x cross validation, although some estimators may
        utilise specialist techniques such as out-of-bag estimates or leave-one-out
        cross-validation.

        Classifiers which override _fit_predict_proba will have the
        ``capability:train_estimate`` tag set to True.

        Generally, this will not be the same as fitting on the whole train data
        then making train predictions. To do this, you should call
        fit(X,y).predict_proba(X)

        Parameters
        ----------
        X : np.ndarray or list
            Input data, any number of channels, equal length series of shape ``(
            n_cases, n_channels, n_timepoints)``
            or 2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
            or list of numpy arrays (any number of channels, unequal length series)
            of shape ``[n_cases]``, 2D np.array ``(n_channels, n_timepoints_i)``,
            where ``n_timepoints_i`` is length of series ``i``. other types are
            allowed and converted into one of the above.

            Different estimators have different capabilities to handle different
            types of input. If ``self.get_tag("capability:multivariate")`` is False,
            they cannot handle multivariate series, so either ``n_channels == 1`` is
            true or X is 2D of shape ``(n_cases, n_timepoints)``. If ``self.get_tag(
            "capability:unequal_length")`` is False, they cannot handle unequal
            length input. In both situations, a ``ValueError`` is raised if X has a
            characteristic that the estimator does not have the capability for is
            passed.
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.
        kwargs : dict
            key word arguments to configure the default cross validation if the base
            class default fit_predict is used (i.e. if function ``_fit_predict`` is
            not overridden. If ``_fit_predict`` is overridden, kwargs may not
            function as expected. If ``_fit_predict`` is not overridden, valid input is
            ``cv_size`` integer, which is the number of cross validation folds to use to
            estimate train data. If ``cv_size`` is not passed, the default is 10.
            If ``cv_size`` is greater than the minimum number of samples in any
            class, it is set to this minimum.

        Returns
        -------
        probabilities : np.ndarray
            2D array of shape ``(n_cases, n_classes)`` - predicted class probabilities
            First dimension indices correspond to instance indices in X,
            second dimension indices correspond to class labels, (i, j)-th entry is
            estimated probability that i-th instance is of class j

        Raises
        ------
        ValueError
            If ``X`` has multivariate series but the estimator does not have
            ``capability:multivariate`` tag set to True.
        ValueError
            If ``X`` has unequal length series but the estimator does not have
            ``capability:unequal_length`` tag set to True.
        ValueError
            If ``cv_size`` is not an integer greater than 0.
        ValueError
            If all classes have fewer than 2 samples, making cross-validation
            impossible.
        """
        X, y = self._fit_setup(X, y)

        y_proba = self._fit_predict_proba(X, y, **kwargs)

        self._fit_complete()
        return y_proba

    def score(
        self, X, y, metric="accuracy", use_proba=False, metric_params=None
    ) -> float:
        """Scores predicted labels against ground truth labels on X.

        Parameters
        ----------
        X : np.ndarray or list
            Input data, any number of channels, equal length series of shape ``(
            n_cases, n_channels, n_timepoints)``
            or 2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
            or list of numpy arrays (any number of channels, unequal length series)
            of shape ``[n_cases]``, 2D np.array ``(n_channels, n_timepoints_i)``,
            where ``n_timepoints_i`` is length of series ``i``. other types are
            allowed and converted into one of the above.

            Different estimators have different capabilities to handle different
            types of input. If ``self.get_tag("capability:multivariate")`` is False,
            they cannot handle multivariate series, so either ``n_channels == 1`` is
            true or X is 2D of shape ``(n_cases, n_timepoints)``. If ``self.get_tag(
            "capability:unequal_length")`` is False, they cannot handle unequal
            length input. In both situations, a ``ValueError`` is raised if X has a
            characteristic that the estimator does not have the capability for is
            passed.
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.
        metric : Union[str, callable], default="accuracy",
            Defines the scoring metric to test the fit of the model. For supported
            strings arguments, check `sklearn.metrics.get_scorer_names`.
        use_proba : bool, default=False,
            Argument to check if scorer works on probability estimates or not.
        metric_params : dict, default=None,
            Contains parameters to be passed to the scoring function. If None, no
            parameters are passed.

        Returns
        -------
        score : float
             Accuracy score of predict(X) vs y.

        Raises
        ------
        ValueError
            If ``metric`` is a string not found in
            ``sklearn.metrics.get_scorer_names()``.
        ValueError
            If ``metric`` is not a string or callable.
        NotFittedError
            If the classifier has not been fitted yet (``fit`` not called).
        """
        self._check_is_fitted()
        self._check_y(y, len(X), update_classes=False)
        _metric_params = metric_params
        if metric_params is None:
            _metric_params = {}
        if isinstance(metric, str):
            __names = get_scorer_names()
            if metric not in __names:
                raise ValueError(
                    f"Metric {metric} is incompatible with `sklearn.metrics.get_scorer`"
                    "function. Valid list of metrics can be obtained using "
                    "the `sklearn.metrics.get_scorer_names` function."
                )
            scorer = get_scorer(metric)
            if use_proba:
                return scorer._score_func(y, self.predict_proba(X), **_metric_params)
            return scorer._score_func(y, self.predict(X), **_metric_params)
        elif callable(metric):
            if use_proba:
                return metric(y, self.predict_proba(X), **_metric_params)
            return metric(y, self.predict(X), **_metric_params)
        else:
            raise ValueError(
                "The metric parameter should be either a string or a callable"
                f", but got {metric} of type {type(metric)}"
            )

    @abstractmethod
    def _fit(self, X, y):
        """Fit time series classifier to training data.

        Abstract method, must be implemented.

        Parameters
        ----------
        X : Train data
            guaranteed to be of a type in self.get_tag("X_inner_type")
            if ``self.get_tag("X_inner_type")`` equals "numpy3D":
                3D np.ndarray of shape ``(n_cases, n_channels, n_timepoints)``
            if ``self.get_tag("X_inner_type")`` equals "np-list":
                list of 2D np.ndarray of shape ``(n_cases)``
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.

        Returns
        -------
        self : BaseClassifier
            Reference to self.

        Notes
        -----
        Changes state by creating a fitted model that updates attributes
        ending in "_".
        """
        ...

    @abstractmethod
    def _predict(self, X) -> np.ndarray:
        """Predicts labels for sequences in X.

        Abstract method, must be implemented.

        Parameters
        ----------
        X : Train data
            guaranteed to be of a type in self.get_tag("X_inner_type")
            if ``self.get_tag("X_inner_type")`` equals "numpy3D":
                3D np.ndarray of shape ``(n_cases, n_channels, n_timepoints)``
            if ``self.get_tag("X_inner_type")`` equals "np-list":
                list of 2D np.ndarray of shape ``(n_cases)``

        Returns
        -------
        predictions : np.ndarray
            shape ``[n_cases]`` - predicted class labels indices correspond to
            instance indices in
        """
        ...

    def _predict_proba(self, X) -> np.ndarray:
        """Predicts labels probabilities for sequences in X.

        Default behaviour is to call _predict and set the predicted class probability
        to 1, other class probabilities to 0. Override if better estimates are
        obtainable.

        Parameters
        ----------
        X : Train data
            guaranteed to be of a type in self.get_tag("X_inner_type")
            if ``self.get_tag("X_inner_type")`` equals "numpy3D":
                3D np.ndarray of shape ``(n_cases, n_channels, n_timepoints)``
            if ``self.get_tag("X_inner_type")`` equals "np-list":
                list of 2D np.ndarray of shape ``(n_cases)``

        Returns
        -------
        probabilities : np.ndarray
            2D array of shape ``(n_cases, n_classes)`` - predicted class probabilities
            First dimension indices correspond to instance indices in X,
            second dimension indices correspond to class labels, (i, j)-th entry is
            estimated probability that i-th instance is of class j
        """
        preds = self._predict(X)
        n_pred = len(preds)
        dists = np.zeros((n_pred, self.n_classes_))
        for i in range(n_pred):
            dists[i, self._class_dictionary[preds[i]]] = 1

        return dists

    def _fit_predict(self, X, y, **kwargs) -> np.ndarray:
        """Fits and predicts labels for sequences in X.

        Parameters
        ----------
        X : Train data
            guaranteed to be of a type in self.get_tag("X_inner_type")
            if ``self.get_tag("X_inner_type")`` equals "numpy3D":
                3D np.ndarray of shape ``(n_cases, n_channels, n_timepoints)``
            if ``self.get_tag("X_inner_type")`` equals "np-list":
                list of 2D np.ndarray of shape ``(n_cases)``
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.

        Returns
        -------
        predictions : np.ndarray
            shape ``[n_cases]`` - predicted class labels indices correspond to
            instance indices in
        """
        cv_size = BaseClassifier._get_folds(kwargs)
        return self._fit_predict_default(X, y, "predict", cv_size)

    def _fit_predict_proba(self, X, y, **kwargs) -> np.ndarray:
        """Fits and predicts labels probabilities for sequences in X.

        Parameters
        ----------
        X : Train data
            guaranteed to be of a type in self.get_tag("X_inner_type")
            if ``self.get_tag("X_inner_type")`` equals "numpy3D":
                3D np.ndarray of shape ``(n_cases, n_channels, n_timepoints)``
            if ``self.get_tag("X_inner_type")`` equals "np-list":
                list of 2D np.ndarray of shape ``(n_cases)``
        y : np.ndarray
            1D np.array of float or str, of shape ``(n_cases)`` - class labels
            (ground truth) for fitting indices corresponding to instance indices in X.

        Returns
        -------
        probabilities : np.ndarray
            2D array of shape ``(n_cases, n_classes)`` - predicted class probabilities
            First dimension indices correspond to instance indices in X,
            second dimension indices correspond to class labels, (i, j)-th entry is
            estimated probability that i-th instance is of class j
        """
        cv_size = BaseClassifier._get_folds(kwargs)
        return self._fit_predict_default(X, y, "predict_proba", cv_size)

    def _fit_complete(self):
        """Mark fitting complete and save the final checkpoint if configured."""
        self.is_fitted = True
        if self.get_tag("capability:checkpointing"):
            self._checkpoint_if_due(force=True)

    def _fit_setup(self, X, y):
        # reset estimator at the start of fit
        self.reset()

        X = self._preprocess_collection(X)
        y = self._check_y(y, self.metadata_["n_cases"])

        if self.get_tag("capability:checkpointing"):
            self._init_checkpoint(X, y)

        return X, y

    def _check_y(self, y, n_cases, update_classes=True, allow_single_class=False):
        """Check y input is valid.

        Must be 1-dimensional and contain only binary or multiclass values.
        """
        if isinstance(y, pd.DataFrame):
            # only accept size 1 dataframe
            if y.shape[1] > 1:
                raise TypeError(
                    "Error in input type for y: y input as pd.DataFrame should have a "
                    "single column series."
                )
            y = y.squeeze().values

        check_classification_y(y, allow_single_class=allow_single_class)

        # Check matching number of labels
        n_labels = y.shape[0]
        if n_cases != n_labels:
            raise ValueError(
                f"Mismatch in number of cases. Found X = {n_cases} and y = {n_labels}"
            )

        if isinstance(y, pd.Series):
            y = pd.Series.to_numpy(y)

        # remember class labels
        if update_classes:
            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.shape[0]
            self._class_dictionary = {}
            for index, class_val in enumerate(self.classes_):
                self._class_dictionary[class_val] = index

        return y

    def _fit_predict_default(self, X, y, method, cv_size=10):
        # fit the classifier to all the data
        self._fit(X, y)

        # predict on training data using cross-validation
        _, counts = np.unique(y, return_counts=True)
        min_class = np.min(counts)
        if min_class < cv_size:
            cv_size = min_class
            if cv_size < 2:
                raise ValueError(
                    f"All classes must have at least 2 values to run the "
                    f"_fit_{method} cross-validation."
                )

        random_state = getattr(self, "random_state", None)
        estimator = _clone_estimator(self, random_state)
        if self.get_tag("capability:checkpointing"):
            # Only the model fitted on the full training set owns the checkpoint.
            estimator.set_params(checkpoint_path=None, checkpoint_interval=None)

        n_jobs = getattr(self, "_n_jobs", None)
        if n_jobs is None:
            n_jobs = getattr(self, "n_jobs", None)

        return cross_val_predict(
            estimator,
            X=X,
            y=y,
            cv=cv_size,
            method=method,
            n_jobs=n_jobs,
        )

    @staticmethod
    def _get_folds(dict):
        """Get the number of CV folds from kwargs dict."""
        cv_size = 10
        if "cv_size" in dict:
            if not isinstance(dict["cv_size"], int) or dict["cv_size"] < 1:
                raise ValueError(
                    "cv_size must be an integer greater than 0, but found "
                    f"{dict['cv_size']}"
                )
            cv_size = dict["cv_size"]
        return cv_size
