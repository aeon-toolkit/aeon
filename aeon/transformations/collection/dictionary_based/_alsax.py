"""Adaptive Localized / Empirical Symbolic Aggregate approXimation (ALSAX)."""

__maintainer__ = ["Ayushagrawal-cse"]
__all__ = ["ALSAX"]

import numpy as np
from numba import get_num_threads, set_num_threads

from aeon.transformations.collection import BaseCollectionTransformer
from aeon.transformations.collection.dictionary_based._paa import PAA
from aeon.transformations.collection.dictionary_based._sax import (
    SAX,
    _extract_windows,
    _parallel_get_sax_symbols,
)
from aeon.utils.validation import check_n_jobs


class ALSAX(BaseCollectionTransformer):
    """ALSAX (Empirical Symbolic Aggregate approXimation) transformer.

    Instead of assuming a standard Gaussian distribution to compute
    breakpoints as in :class:`SAX`, ALSAX estimates the empirical cumulative
    distribution function (ECDF) directly from the training data using lower
    empirical quantiles.

    Parameters
    ----------
    n_segments : int, default = 8
        Number of segments for the PAA; each segment is represented by a symbol.
    alphabet_size : int, default = 4
        Size of the alphabet used to discretize the PAA segments.
    alphabet : list or np.ndarray, default = None
        Custom alphabet symbols of length ``alphabet_size``. If None, integer
        indices from ``0`` to ``alphabet_size - 1`` are returned.
    window_size : int, default = None
        Size of the sliding window. If None, the whole time series is used.
    stride : int, default = 1
        Stride for the sliding window when ``window_size`` is not None.
    n_jobs : int, default = 1
        Number of jobs to run in parallel for `fit` and `transform`.
    znormalize : bool, default = True
        Whether to z-normalize each series/window before PAA.

    References
    ----------
    .. [1] ALSAX, AALTD 2025.
       https://github.com/MSD-IRIMAS/ALSAX

    Examples
    --------
    >>> from aeon.transformations.collection.dictionary_based import ALSAX
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> alsax = ALSAX(n_segments=10, alphabet_size=8)
    >>> X_train_alsax = alsax.fit_transform(X_train)
    >>> X_test_alsax = alsax.transform(X_test)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "fit_is_empty": False,
        "algorithm_type": "dictionary",
    }

    def __init__(
        self,
        n_segments: int = 8,
        alphabet_size: int = 4,
        alphabet: list = None,
        window_size: int = None,
        stride: int = 1,
        n_jobs: int = 1,
        znormalize: bool = True,
    ):
        self.n_segments = n_segments
        self.alphabet_size = alphabet_size
        self.alphabet = alphabet
        self.window_size = window_size
        self.stride = stride
        self.n_jobs = n_jobs
        self.znormalize = znormalize
        super().__init__()

    def _validate_parameters(self, n_timepoints: int):
        if self.alphabet_size <= 0:
            raise ValueError("alphabet_size must be greater than 0")
        if self.alphabet is not None and len(self.alphabet) != self.alphabet_size:
            raise ValueError("The length of alphabet must be equal to alphabet_size.")
        if self.window_size is None:
            return
        if not isinstance(self.window_size, int):
            raise TypeError("window_size must be an integer or None")
        if self.window_size <= 0:
            raise ValueError("window_size must be greater than 0")
        if self.window_size > n_timepoints:
            raise ValueError("window_size cannot be greater than the series length")
        if self.window_size < self.n_segments:
            raise ValueError("window_size must be at least as large as n_segments")
        if not isinstance(self.stride, int) or self.stride <= 0:
            raise ValueError("stride must be a positive integer")

    def _get_paa(self, X: np.ndarray) -> np.ndarray:
        """Optionally z-normalize and apply PAA."""
        if self.znormalize:
            X = SAX._z_normalize(X)
        paa = PAA(n_segments=self.n_segments, n_jobs=self._n_jobs)
        return paa.fit_transform(X=X)

    def _generate_breakpoints(self, values: np.ndarray):
        """Compute empirical breakpoints and midpoints from flattened values."""
        flat = np.asarray(values, dtype=np.float64).ravel()
        if self.alphabet_size == 1:
            breakpoints = np.array([], dtype=np.float64)
        else:
            probs = np.arange(1, self.alphabet_size, dtype=np.float64) / (
                self.alphabet_size
            )
            breakpoints = np.quantile(flat, probs, method="lower")

        mid_probs = np.arange(1, 2 * self.alphabet_size, 2, dtype=np.float64) / (
            2 * self.alphabet_size
        )
        breakpoints_mid = np.quantile(flat, mid_probs, method="lower")
        return breakpoints, breakpoints_mid

    def _fit(self, X: np.ndarray, y=None):
        """Estimate empirical breakpoints from training data."""
        self._validate_parameters(X.shape[-1])
        self._n_jobs = check_n_jobs(self.n_jobs)

        if self.window_size is None:
            X_paa = self._get_paa(X)
            self.breakpoints_, self.breakpoints_mid_ = self._generate_breakpoints(X_paa)
            return self

        n_cases, n_channels, _ = X.shape
        X_windows = _extract_windows(
            X, window_size=self.window_size, stride=self.stride
        )
        n_windows = X_windows.shape[2]
        X_windows_3d = X_windows.transpose(0, 2, 1, 3).reshape(
            n_cases * n_windows, n_channels, self.window_size
        )
        if self.znormalize:
            X_windows_3d = SAX._z_normalize(X_windows_3d)

        paa = PAA(n_segments=self.n_segments, n_jobs=self._n_jobs)
        X_paa = paa.fit_transform(X_windows_3d)
        self.breakpoints_, self.breakpoints_mid_ = self._generate_breakpoints(X_paa)
        return self

    def _transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """Transform time series into ALSAX symbols using fitted breakpoints."""
        self._validate_parameters(X.shape[-1])
        n_cases, n_channels, _ = X.shape

        if self.window_size is None:
            X_paa = self._get_paa(X)
            return self._get_alsax_symbols(X_paa)

        X_windows = _extract_windows(
            X, window_size=self.window_size, stride=self.stride
        )
        n_windows = X_windows.shape[2]
        X_windows_3d = X_windows.transpose(0, 2, 1, 3).reshape(
            n_cases * n_windows, n_channels, self.window_size
        )

        if not self.znormalize:
            X_windows_norm = X_windows_3d
            self._window_means_ = None
            self._window_stds_ = None
        else:
            X_windows_norm, means, stds = SAX._z_normalize(
                X_windows_3d, return_stats=True
            )
            self._window_means_ = means.reshape(
                n_cases, n_windows, n_channels, 1
            ).transpose(0, 2, 1, 3)
            self._window_stds_ = stds.reshape(
                n_cases, n_windows, n_channels, 1
            ).transpose(0, 2, 1, 3)

        paa = PAA(n_segments=self.n_segments, n_jobs=self._n_jobs)
        X_paa = paa.fit_transform(X_windows_norm)
        symbols = self._get_alsax_symbols(X_paa)
        return symbols.reshape(
            n_cases, n_windows, n_channels, self.n_segments
        ).transpose(0, 2, 1, 3)

    def _get_alsax_symbols(self, X_paa: np.ndarray) -> np.ndarray:
        """Map PAA segments to discrete symbols using fitted breakpoints."""
        prev_threads = get_num_threads()
        _n_jobs = check_n_jobs(self.n_jobs)
        try:
            set_num_threads(self._n_jobs)
            return _parallel_get_sax_symbols(
                X_paa,
                breakpoints=self.breakpoints_,
                right=True,
                alphabet=self.alphabet,
            )
        finally:
            set_num_threads(prev_threads)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return {"n_segments": 10, "alphabet_size": 8}
