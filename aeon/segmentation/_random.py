"""RandomSegmenter class, randomly segments a series."""

import numpy as np
from sklearn.utils.validation import check_random_state

from aeon.segmentation.base import BaseSegmenter


class RandomSegmenter(BaseSegmenter):
    """Random Segmenter.

    Randomly segments a time series into a specified number of segments
    at random cut points.

    Parameters
    ----------
    n_segments : int, default=2
        Number of segments to split the time series into  (must be >= 2).
    random_state : int, RandomState instance or None, default=None
        Random seed for reproducibility.

    Examples
    --------
        >>> from aeon.segmentation import RandomSegmenter
        >>> segmenter = RandomSegmenter(n_segments=3)
        >>> from aeon.testing.data_generation import make_example_1d_numpy
        >>> X = make_example_1d_numpy(n_timepoints=100, random_state=0)
        >>> found_cps = segmenter.fit_predict(X)
    """

    _tags = {
        "capability:missing_values": True,
        "capability:multivariate": True,
        "fit_is_empty": False,
        "returns_dense": True,
    }

    def __init__(self, random_state=None, n_segments: int = 2):
        self.random_state = random_state
        self.breakpoints_ = []
        super().__init__(axis=1, n_segments=n_segments)

    def _fit(self, X, y=None):
        """Fit the dummy segmenter.

        Parameters
        ----------
        X : 2D np.ndarray
            Time series of shape `(n_channels, n_timepoints)`
        y : np.ndarray or None, default = None

        Returns
        -------
        self : reference to self.
        """
        length = X.shape[1]

        rng = check_random_state(self.random_state)
        points = rng.choice(np.arange(1, length), self.n_segments - 1, replace=False)
        self.breakpoints_ = np.sort(points)
        return self

    def _predict(self, X):
        """Generate breakpoints."""
        return np.array(self.breakpoints_)
