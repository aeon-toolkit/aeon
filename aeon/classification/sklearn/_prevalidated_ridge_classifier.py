"""Prevalidated ridge vector classifier. Fits sklearn conventions."""

__maintainer__ = []
__all__ = ["PrevalidatedRidgeClassifier"]

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from aeon.utils.sklearn import _check_sklearn_X, _reset_sklearn_estimator

EPS = np.finfo(np.float32).eps
LOG_EPS = np.log(EPS)


def _softmax(X):
    """Apply a numerically-clipped softmax."""
    exp_X = np.exp(X.clip(LOG_EPS, -LOG_EPS))
    return exp_X / np.sum(exp_X, axis=-1, keepdims=True)


def _log_loss(c, *args):
    """Log loss function used in the lambda search."""
    Y, Y_loocv, B0 = args

    P = _softmax(c * Y_loocv + B0)

    return -np.log((Y * P).max(1)).sum()


class PrevalidatedRidgeClassifier(ClassifierMixin, BaseEstimator):
    """Prevalidated ridge classifier for tabular data.

    Prevalidated Ridge Regression [1]_ is a probabilistic classifier based on
    efficiently tuned ridge regression. It uses efficient leave-one-out
    cross-validation to select the ridge parameter and calibrate the resulting class
    probabilities. This implementation is intended for 2D tabular input.

    The method expects features to be appropriately centred and standardised. Feature
    scaling is deliberately not performed internally, allowing the preprocessing to
    be chosen for the data. For example, use ``StandardScaler`` in a pipeline as shown
    below. Features with a standard deviation below ``1e-6`` are omitted during
    fitting and assigned zero coefficients in ``coef_``.

    Parameters
    ----------
    lambdas : np.ndarray or None, default=None
        Ridge parameters to search over. If None, a simple default grid is used.

    Attributes
    ----------
    classes_ : np.ndarray of shape (n_classes,)
        The class labels found in the training data.
    n_classes_ : int
        The number of classes found in the training data.
    n_cases_ : int
        The number of cases in the training data.
    n_atts_ : int
        The number of features in the training data.
    lambdas_ : np.ndarray of shape (n_lambdas,)
        The validated ridge parameters searched during fitting.
    lambda_ : np.float32
        The ridge parameter selected using prevalidated log loss.
    scale_ : np.float32
        The probability calibration scale selected during fitting.
    coef_ : np.ndarray of shape (n_classes, n_atts_)
        Coefficients for each class and input feature. Features omitted due to low
        variance have coefficients of zero.
    intercept_ : np.ndarray of shape (n_classes,)
        Intercept for each class.
    mask_ : np.ndarray of shape (n_atts_)
        Boolean mask indicating features omitted due to low variance.
    label_binarizer_ : sklearn.preprocessing.LabelBinarizer
        Label binarizer fitted to the training class labels.
    best_loss_ : float
        Prevalidated log loss, summed over the training cases, for the selected
        ridge parameter and calibration scale.

    References
    ----------
    .. [1] Dempster, A., Webb, G. I., and Schmidt, D. F.,
       "Prevalidated Ridge Regression is a Highly-Efficient Drop-In Replacement
       for Logistic Regression for High-Dimensional Data", 2024,
       https://arxiv.org/abs/2401.15610

    Notes
    -----
    Directly adapted from the original implementation
    https://github.com/angus924/preval with owner permission.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> from aeon.classification.sklearn import PrevalidatedRidgeClassifier
    >>> X, y = make_classification(n_samples=30, n_features=5, random_state=0)
    >>> clf = make_pipeline(StandardScaler(), PrevalidatedRidgeClassifier())
    >>> clf.fit(X, y)
    Pipeline(...)
    >>> y_pred = clf.predict(X)
    """

    def __init__(self, lambdas=None):
        self.lambdas = lambdas

    def fit(self, X, y):
        """Fit the prevalidated ridge classifier on cases (X,y).

        Parameters
        ----------
        X : 2d array-like of shape = [n_cases, n_attributes]
            The training data.
        y : array-like, shape = [n_cases]
            The class labels.

        Returns
        -------
        self :
            Reference to self.

        Notes
        -----
        Changes state by creating a fitted model that updates attributes ending in "_".
        If only one class is seen no model is fitted, and that class is always
        predicted.
        """
        _reset_sklearn_estimator(self)

        X = _check_sklearn_X(self, X)
        X, y = validate_data(
            self,
            X=X,
            y=y,
            ensure_min_samples=2,
            accept_sparse=False,
            dtype=np.float32,
        )
        check_classification_targets(y)

        if self.lambdas is None:
            self.lambdas_ = np.logspace(-3, 3, 10).astype(np.float32)
        else:
            self.lambdas_ = np.asarray(self.lambdas, dtype=np.float32).reshape(-1)

        if self.lambdas_.size == 0:
            raise ValueError("lambdas must contain at least one positive value.")
        if not np.all(np.isfinite(self.lambdas_)):
            raise ValueError("lambdas must contain only finite values.")
        if np.any(self.lambdas_ <= 0):
            raise ValueError("lambdas must contain only positive values.")

        self.n_cases_, self.n_atts_ = X.shape
        self.classes_ = np.unique(y)
        self.n_classes_ = self.classes_.shape[0]

        # escape if only one class seen
        if self.n_classes_ == 1:
            self._is_fitted = True
            return self

        if not np.isfinite(np.vdot(X, X)):
            raise ValueError(
                "The sum of squares of X overflows float32, X should be standardised "
                "before fitting."
            )

        # drop low-variance columns
        self.mask_ = X.std(0) < 1e-6
        X = X[:, ~self.mask_]

        X = np.hstack((np.ones((X.shape[0], 1), dtype=np.float32), X))

        n, p = X.shape

        # encode class as regression target, Y in {-1, +1}
        self.label_binarizer_ = LabelBinarizer(neg_label=-1)
        Y = self.label_binarizer_.fit_transform(y).astype(np.float32)

        # fix for binary classes
        if Y.shape[-1] == 1:
            Y = np.hstack((-Y, Y))

        # keep the uncentred +/-1 targets for the log loss, then centre Y
        Y_signed = Y
        target_mean = Y.mean(0)
        Y = Y - target_mean

        # svd via eigendecomposition
        # on X^T X (for n >= p)
        # on X X^T (for n < p)
        if n >= p:
            batch_size = 4_096

            G = np.zeros((p, p), dtype=np.float32)
            for i in range(0, X.shape[0], batch_size):
                G = G + (X[i : i + batch_size].T @ X[i : i + batch_size])
            S2, V = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            U = (X @ V) * (1 / S)

        else:
            G = X @ X.T
            S2, U = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            V = (X.T @ U) * (1 / S)

        R = U * S
        R2 = R**2
        RTY = R.T @ Y

        best_loss = np.inf
        calibration_scale = np.float32(1.0)
        self.lambda_ = None

        for lambda_ in self.lambdas_:
            alpha_hat = (1 / (S2[:, None] + lambda_)) * RTY

            Y_hat = R @ alpha_hat

            # "full fit" residuals for given alpha
            E = Y - Y_hat

            # diagonal of hat matrix
            diag_H = (R2 / (S2 + lambda_)).sum(1)

            # loocv residuals
            E_loocv = E / (1 - diag_H[:, None]).clip(EPS)

            # difference between overall residuals and loocv residuals
            delta = E_loocv - E

            # loocv predictions
            Y_loocv = Y_hat - delta

            result = minimize(
                fun=_log_loss,
                x0=1.0,
                args=(Y_signed, Y_loocv, target_mean),
                method="BFGS",
                jac="2-point",
            )
            # use of Y_hat in place of Y_loocv in minimize gives "naive scaling"

            nll = result.fun

            if nll < best_loss:
                best_loss = nll
                calibration_scale = np.float32(result.x.item())
                self.lambda_ = lambda_
                alpha_hat_best = alpha_hat

        self.scale_ = calibration_scale
        self.lambda_ = np.float32(self.lambda_)
        reference_coef = self.scale_ * (V @ alpha_hat_best)
        self.intercept_ = target_mean + reference_coef[0]
        self.coef_ = np.zeros(
            (len(self.classes_), self.n_atts_), dtype=reference_coef.dtype
        )
        self.coef_[:, ~self.mask_] = reference_coef[1:].T
        self.best_loss_ = best_loss

        self._is_fitted = True
        return self

    def __sklearn_is_fitted__(self):
        """Check fitted status and return a Boolean value."""
        return getattr(self, "_is_fitted", False)

    def predict(self, X) -> np.ndarray:
        """Predict for all cases in X. Built on top of predict_proba.

        Parameters
        ----------
        X : 2d array-like of shape = [n_cases, n_attributes]
            The data to make predictions for.

        Returns
        -------
        y : array-like, shape = [n_cases]
            Predicted class labels.
        """
        preds = self.predict_proba(X).argmax(1)
        return self.classes_[preds]

    def predict_proba(self, X) -> np.ndarray:
        """Probability estimates for each class for all cases in X.

        Parameters
        ----------
        X : 2d array-like of shape = [n_cases, n_attributes]
            The data to make predictions for.

        Returns
        -------
        y : array-like, shape = [n_cases, n_classes_]
            Predicted probabilities using the ordering in classes_.
        """
        check_is_fitted(self)
        X = _check_sklearn_X(self, X)
        X = validate_data(self, X=X, reset=False, accept_sparse=False, dtype=np.float32)

        # treat case of single class seen in fit
        if self.n_classes_ == 1:
            return np.ones((X.shape[0], 1), dtype=np.float32)

        return _softmax(X @ self.coef_.T + self.intercept_)
