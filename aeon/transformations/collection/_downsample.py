"""Downsample transformer."""

__maintainer__ = []
__all__ = ["DownsampleTransformer"]

import math

import numpy as np

from aeon.transformations.collection.base import BaseCollectionTransformer


def _ratio_rel_tol(*values) -> float:
    """Return relative tolerance scaled to the coarsest floating-point input."""
    eps = max(
        (float(np.finfo(v.dtype).eps) for v in values if isinstance(v, np.floating)),
        default=0.0,
    )
    return max(1e-9, 2.0 * eps)


def _decimation_step(
    observed: float,
    step: int,
    expected: float,
    min_step: int,
    error_prefix: str,
    requirement: str,
    rel_tol: float = 1e-9,
) -> int:
    """Return integer decimation step if observed matches expected, or raise."""
    if step < min_step or not math.isclose(observed, expected, rel_tol=rel_tol):
        raise ValueError(
            f"{error_prefix} is not achievable by decimation: {requirement}."
        )
    return step


class DownsampleTransformer(BaseCollectionTransformer):
    """Downsample the time dimension of a collection of time series.

    Downsamples by keeping every ``n``-th timepoint (decimation). Because only
    integer decimation steps are supported, ``source_sfreq / target_sfreq`` (when
    ``downsample_by="frequency"``) must be an integer, and ``proportion`` (when
    ``downsample_by="proportion"``) must be of the form ``1 - 1/n`` for an
    integer ``n >= 2``.

    Parameters
    ----------
    downsample_by : str, default="frequency"
        The method to downsample by, either "frequency" or "proportion".
    source_sfreq : float, default=2.0
        The source sampling frequency in Hz. Must be strictly positive, with
        ``source_sfreq >= target_sfreq`` and ``source_sfreq / target_sfreq``
        equal to an integer. Required if ``downsample_by = "frequency"``.
    target_sfreq : int or float, default=1.0
        The target sampling frequency in Hz. Must be strictly positive, with
        ``source_sfreq / target_sfreq`` equal to an integer. Required if
        ``downsample_by = "frequency"``.
    proportion : float or None, default=None
        The proportion between 0 and 1 to remove by decimation. Must be of the
        form ``1 - 1/n`` for an integer ``n >= 2`` (for example ``0.5``,
        ``2/3``, or ``0.8``). Required if ``downsample_by = "proportion"``.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon.transformations.collection import DownsampleTransformer
    >>> # unequal length collection of time series
    >>> X = [np.array([[1, 2, 3, 4, 5, 6]]), np.array([[7, 8, 9, 10]])]
    >>> transformer = DownsampleTransformer(
    ...     downsample_by="frequency",
    ...     source_sfreq=2.0,
    ...     target_sfreq=1.0,
    ... )
    >>> transformer.fit_transform(X)
    [array([[1, 3, 5]]), array([[7, 9]])]
    >>> # same downsampling, but by proportion instead of frequency
    >>> transformer.set_params(downsample_by="proportion", proportion=0.5)
    DownsampleTransformer(downsample_by='proportion', proportion=0.5)
    >>> transformer.fit_transform(X)
    [array([[1, 3, 5]]), array([[7, 9]])]
    """

    _tags = {
        "X_inner_type": ["np-list", "numpy3D"],
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "fit_is_empty": True,
    }

    def __init__(
        self,
        downsample_by="frequency",
        source_sfreq: float = 2.0,
        target_sfreq: float = 1.0,
        proportion=None,
    ):
        self.downsample_by = downsample_by
        self.source_sfreq = source_sfreq
        self.target_sfreq = target_sfreq
        self.proportion = proportion
        super().__init__()

    def _transform(self, X, y=None):
        """Transform the input collection to downsampled collection.

        Parameters
        ----------
        X : list or np.ndarray of shape (n_cases, n_channels, n_timepoints)
            Input time series collection where n_timepoints can vary over cases.
        y : None
            Ignored for interface compatibility, by default None.

        Returns
        -------
        list of 2D numpy arrays of shape [(n_channels, n_timepoints_downsampled), ...]
        or np.ndarray of shape (n_cases, n_channels, n_timepoints_downsampled)
            Downsampled time series collection.
        """
        self._check_parameters()

        if self.downsample_by == "frequency":
            ratio = float(self.source_sfreq) / float(self.target_sfreq)
            nearest = int(round(ratio))
            step = _decimation_step(
                ratio,
                nearest,
                float(nearest),
                1,
                f"frequency ratio of {ratio:.6g}",
                "source_sfreq / target_sfreq must be an integer",
                rel_tol=_ratio_rel_tol(self.source_sfreq, self.target_sfreq),
            )
        elif self.downsample_by == "proportion":
            prop = float(self.proportion)
            nearest = int(round(1.0 / (1.0 - prop)))
            step = _decimation_step(
                prop,
                nearest,
                1.0 - 1.0 / nearest if nearest > 0 else 0.0,
                2,
                f"proportion of {prop:.6g}",
                "proportion must be of the form 1 - 1/n for an integer n >= 2",
                rel_tol=_ratio_rel_tol(self.proportion),
            )

        X_downsampled = []
        for x in X:
            n_timepoints = x.shape[-1]
            indices = np.arange(0, n_timepoints, step)
            X_downsampled.append(x[:, indices])

        if isinstance(X, np.ndarray):
            return np.asarray(X_downsampled)
        else:
            return X_downsampled

    def _check_parameters(self):
        """Check the values of parameters passed to DownsampleTransformer.

        Raises
        ------
        ValueError
            If `downsample_by` is not "frequency" or "proportion".
            If `source_sfreq` or `target_sfreq` are not strictly positive when
            `downsample_by = "frequency"`.
            If `source_sfreq` < `target_sfreq` when `downsample_by = "frequency"`.
            If `proportion` is not between 0-1 when `downsample_by = "proportion"`.
        """
        if self.downsample_by not in ["frequency", "proportion"]:
            raise ValueError('downsample_by must be either "frequency" or "proportion"')

        if self.downsample_by == "frequency":
            if self.source_sfreq is None or self.target_sfreq is None:
                raise ValueError("source_sfreq and target_sfreq must be provided")
            if self.source_sfreq <= 0 or self.target_sfreq <= 0:
                raise ValueError(
                    "source_sfreq and target_sfreq must be strictly positive."
                )
            if self.source_sfreq < self.target_sfreq:
                raise ValueError("source_sfreq must be > target_sfreq")

        if self.downsample_by == "proportion":
            if self.proportion is None or not (0 < self.proportion < 1):
                raise ValueError("proportion must be provided and between 0-1.")
