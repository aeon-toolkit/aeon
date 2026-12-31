"""
Base class for estimators that fit collections of time series.

    class name: BaseCollectionEstimator

Defining methods:
    preprocessing         - ``_preprocess_collection(self, X, store_metadata=True)``
    input checking        - ``_check_X(self, X)``
    input conversion      - ``_convert_X(self, X)``
    shape checking        - ``_check_shape(self, X)``

Inherited inspection methods:
    hyper-parameter inspection  - ``get_params()``
    fitted parameter inspection - ``get_fitted_params()``

State:
    fitted model/strategy   - by convention, any attributes ending in "_"
    fitted state flag       - is_fitted (attribute)
    fitted state inspection - _check_is_fitted()
"""

from abc import abstractmethod

import numpy as np

from aeon.base._base import BaseAeonEstimator
from aeon.utils.preprocessing import (
    _check_collection,
    _convert_collection_type,
    _get_collection_metadata,
    _reshape_np_list,
)
from aeon.utils.validation.collection import get_n_channels, get_n_timepoints


class BaseCollectionEstimator(BaseAeonEstimator):
    """
    Base class for estimators that use collections of time series for ``fit``.

    Provides functions that are common to estimators which use collections such as
    ``BaseClassifier``, ``BaseRegressor``, ``BaseClusterer``, ``BaseSimilaritySearch``
    and ``BaseCollectionTransformer``. Functionality includes checking and
    conversion of input in ``fit``, ``predict`` and ``predict_proba``, where relevant.

    It also stores the common default tags used by all the subclasses and meta data
    describing the characteristics of time series passed to ``fit``.

    Attributes
    ----------
    metadata_ : dict
        Metadata about the time series collection seen in ``fit``, describing
        characteristics such as ``n_cases``, ``n_channels``, ``n_timepoints``,
        ``multivariate``, ``unequal_length``, and ``missing_values``.
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": False,
        "capability:unequal_length": False,
        "X_inner_type": "numpy3D",
    }

    @abstractmethod
    def __init__(self):
        self.metadata_ = {}  # metadata/properties of data seen in fit

        super().__init__()

    def _preprocess_collection(self, X, store_metadata=True):
        """
        Preprocess input X prior to calling fit.

        1. Checks the characteristics of X and that self can handle the data
        2. Stores metadata about X in self.metadata_ if store_metadata is True
        3. Converts X to X_inner_type if necessary

        Parameters
        ----------
        X : collection
            See ``aeon.utils.COLLECTIONS_DATA_TYPES`` for details on aeon supported
            data structures.
        store_metadata : bool, default=True
            Whether to store metadata about ``X`` in ``self.metadata_``.

        Returns
        -------
        X : collection
            Processed ``X``. A data structure of type ``self.get_tag("X_inner_type")``.

        Raises
        ------
        ValueError
            If ``X`` is an invalid type or has characteristics that the estimator cannot
            handle.

        See Also
        --------
        _check_X :
            Function that checks ``X`` is valid before conversion.
        _convert_X :
            Function that converts to inner type.

        Examples
        --------
        >>> from aeon.testing.mock_estimators import MockClassifier
        >>> from aeon.testing.data_generation import make_example_2d_numpy_collection
        >>> clf = MockClassifier()
        >>> X, _ = make_example_2d_numpy_collection(n_cases=10, n_timepoints=20)
        >>> X2 = clf._preprocess_collection(X)
        >>> X2.shape
        (10, 1, 20)
        """
        if isinstance(X, list) and isinstance(X[0], np.ndarray):
            X = self._reshape_np_list(X)

        meta = self._check_X(X)
        if len(self.metadata_) == 0 and store_metadata:
            self.metadata_ = meta

        return self._convert_X(X)

    def _check_X(self, X):
        """
        Check classifier input X is valid.

        Check if the input data is a compatible type, and that this estimator is
        able to handle the data characteristics.
        This is done by matching the capabilities of the estimator against the metadata
        for ``X`` i.e., univariate/multivariate, equal length/unequal length
        and no missing values/missing values.

        Parameters
        ----------
        X : collection
           See ``aeon.utils.COLLECTIONS_DATA_TYPES`` for details on aeon supported
           data structures.

        Returns
        -------
        metadata : dict
            Metadata about ```X```, with flags:
            ``metadata["multivariate"]`` : whether ``X`` has more than one channel or
            not
            ``metadata["missing_values"]`` : whether ``X`` has missing values or not
            ``metadata["unequal_length"]`` : whether ``X`` contains unequal length
            series.
            ``metadata["n_cases"]`` : number of cases in ``X``
            ``metadata["n_channels"]`` : number of channels in ``X``
            ``metadata["n_timepoints"]`` : number of timepoints in ``X`` if equal
            length, else ``None``

        Raises
        ------
        ValueError
            If ``X`` is an invalid type or has characteristics that the estimator cannot
            handle.

        See Also
        --------
        _convert_X :
            Function that converts ``X`` after it has been checked.

        Examples
        --------
        >>> from aeon.testing.mock_estimators import MockClassifierFullTags
        >>> from aeon.testing.data_generation import make_example_3d_numpy
        >>> clf = MockClassifierFullTags()
        >>> X, _ = make_example_3d_numpy(n_channels=3) # X is equal length, multivariate
        >>> meta = clf._check_X(X) # Classifier can handle this
        """
        # Skip this wrapper so warnings still point to the caller of _check_X.
        return _check_collection(
            X,
            self.get_tag,
            estimator_name=type(self).__name__,
            get_metadata=self._get_X_metadata,
            stacklevel=3,
        )

    def _convert_X(self, X):
        """
        Convert ``X`` to type defined by tag ``X_inner_type``.

        If the input data is already an allowed type, it is returned unchanged.

        If multiple types are allowed by ``self``, then the best
        one for the type of input data is selected. So, for example, if
        ``X_inner_tag`` is ["np-list", "numpy3D"] and an df-list is passed, it will
        be converted to ``numpy3D`` if the series are equal length, and np-list
        if the series are unequal length.

        Parameters
        ----------
        X : collection
           See ``aeon.utils.COLLECTIONS_DATA_TYPES`` for details on aeon supported
           data structures.

        Returns
        -------
        X : collection
            Converted ``X``. A data structure of type ``self.get_tag("X_inner_type")``.

        See Also
        --------
        _check_X :
            Function that checks ``X`` is valid and finds metadata.

        Examples
        --------
        >>> from aeon.testing.mock_estimators import MockClassifier
        >>> from aeon.testing.data_generation import make_example_3d_numpy_list
        >>> from aeon.utils.validation.collection import get_type
        >>> clf = MockClassifier()
        >>> X, _ = make_example_3d_numpy_list(max_n_timepoints=8)
        >>> get_type(X)
        'np-list'
        >>> clf.get_tag("X_inner_type")
        'numpy3D'
        >>> X2 = clf._convert_X(X)
        >>> get_type(X2)
        'numpy3D'
        """
        return _convert_collection_type(
            X,
            self.get_tag("X_inner_type"),
            self.metadata_,
            get_metadata=self._get_X_metadata,
        )

    def _check_shape(self, X):
        """
        Check that the shape of ``X`` is consistent with the data seen in fit.

        Parameters
        ----------
        X : data structure
            Must be of type ``aeon.registry.COLLECTIONS_DATA_TYPES``.

        Raises
        ------
        ValueError
            If the shape of ``X`` is not consistent with the data seen in fit.
        """
        # if metadata is empty, then we have not seen any data in fit. If the estimator
        # has not been fitted, then _is_fitted should catch this.
        # there are valid cases where metadata is empty and the estimator has been
        # fitted, i.e. deep learner loading.
        if len(self.metadata_) != 0:
            if not self.get_tag("capability:unequal_length"):
                nt = get_n_timepoints(X)
                if nt != self.metadata_["n_timepoints"]:
                    raise ValueError(
                        "X has different length to the data seen in fit but "
                        "this classifier cannot handle unequal length series. "
                        f"length of train set was {self.metadata_['n_timepoints']}",
                        f" length in predict is {nt}.",
                    )
            if self.get_tag("capability:multivariate"):
                nc = get_n_channels(X)
                if nc != self.metadata_["n_channels"]:
                    raise ValueError(
                        "X has different number of channels to the data seen in fit "
                        "number of channels in train set was ",
                        f"{self.metadata_['n_channels']} but in predict it is {nc}.",
                    )

    @staticmethod
    def _get_X_metadata(X):
        return _get_collection_metadata(X)

    @staticmethod
    def _reshape_np_list(X):
        """Reshape 1D numpy to be 2D."""
        return _reshape_np_list(X)
