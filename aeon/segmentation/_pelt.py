"""PELT (Pruned Exact Linear Time) Segmenter.

Changepoint detection via dynamic programming with an exact pruning rule.
Expected complexity is O(n) when the number of changepoints grows linearly
with series length n. Supports L2 (mean change) and Gaussian log-likelihood
(mean + variance change) cost functions, BIC/AIC penalties, and multivariate
time series.

Notes
-----
Based on the work from [1]_.

References
----------
.. [1] Killick, R., Fearnhead, P. & Eckley, I.A. (2012).
   "Optimal detection of changepoints with a linear computational cost."
   Journal of the American Statistical Association, 107(500), 1590-1598.
   https://doi.org/10.1080/01621459.2012.737745
"""

__maintainer__ = ["shivamkumxr"]
__all__ = ["PELTSegmenter"]

import numpy as np
from numba import njit

from aeon.segmentation.base import BaseSegmenter
from aeon.utils.numba.general import is_constant


@njit(cache=True)
def _cost_l2_numba(S: np.ndarray, SS: np.ndarray, start: int, end: int) -> float:
    length = end - start
    n_channels = S.shape[1]
    total = 0.0
    for c in range(n_channels):
        diff_s = S[end, c] - S[start, c]
        diff_ss = SS[end, c] - SS[start, c]
        dev = diff_ss - (diff_s * diff_s) / length
        if dev > 0.0:
            total += dev
    return total


@njit(cache=True)
def _cost_normal_numba(
    S: np.ndarray, SS: np.ndarray, start: int, end: int, eps: np.ndarray
) -> float:
    length = end - start
    n_channels = S.shape[1]
    total = 0.0
    for c in range(n_channels):
        diff_s = S[end, c] - S[start, c]
        diff_ss = SS[end, c] - SS[start, c]
        mean_c = diff_s / length
        var = diff_ss / length - mean_c * mean_c
        if var < 0.0:
            var = 0.0
        total += length * np.log(var + eps[c])
    return total


@njit(cache=True)
def _pelt_dp_loop(
    S: np.ndarray,
    SS: np.ndarray,
    grid: np.ndarray,
    pen: float,
    min_size: int,
    cost_type: int,
    eps: np.ndarray,
) -> np.ndarray:
    n_timepoints = S.shape[0] - 1
    F = np.full(n_timepoints + 1, np.inf, dtype=np.float64)
    F[0] = -pen
    last_cp = np.zeros(n_timepoints + 1, dtype=np.int64)
    expire = np.full(n_timepoints + 1, n_timepoints + 1, dtype=np.int64)

    candidates = np.zeros(n_timepoints + 1, dtype=np.int64)
    candidates[0] = 0
    n_candidates = 1

    cand_costs = np.zeros(n_timepoints + 1, dtype=np.float64)
    cand_evaluated = np.zeros(n_timepoints + 1, dtype=np.bool_)

    n_grid = len(grid)
    for g_idx in range(1, n_grid):
        t = grid[g_idx]

        # Drop candidates that have expired by current time t
        new_n_candidates = 0
        for i in range(n_candidates):
            tau = candidates[i]
            if expire[tau] > t:
                candidates[new_n_candidates] = tau
                new_n_candidates += 1
        n_candidates = new_n_candidates

        best_cost = np.inf
        best_tau = 0

        for i in range(n_candidates):
            tau = candidates[i]
            if t - tau >= min_size:
                if cost_type == 0:
                    c = _cost_l2_numba(S, SS, tau, t)
                else:
                    c = _cost_normal_numba(S, SS, tau, t, eps)
                cand_costs[i] = c
                cand_evaluated[i] = True
                total = F[tau] + c + pen
                if total < best_cost:
                    best_cost = total
                    best_tau = tau
            else:
                cand_evaluated[i] = False

        F[t] = best_cost
        last_cp[t] = best_tau

        # Pruning rule with delayed expiration for min_size >= 2
        if np.isfinite(F[t]):
            for i in range(n_candidates):
                if cand_evaluated[i]:
                    tau = candidates[i]
                    c = cand_costs[i]
                    if F[tau] + c >= F[t]:
                        exp_t = t + min_size
                        if exp_t < expire[tau]:
                            expire[tau] = exp_t

        if t >= min_size and np.isfinite(F[t]):
            candidates[n_candidates] = t
            n_candidates += 1

    # Backtrack optimal changepoint sequence
    curr = n_timepoints
    count = 0
    while last_cp[curr] != 0:
        count += 1
        curr = last_cp[curr]

    changepoints = np.empty(count, dtype=np.int64)
    curr = n_timepoints
    idx = count - 1
    while last_cp[curr] != 0:
        changepoints[idx] = last_cp[curr]
        curr = last_cp[curr]
        idx -= 1

    return changepoints


def _estimate_noise_std(X: np.ndarray) -> np.ndarray:
    """Estimate per-channel noise standard deviation via MAD of differences."""
    n_channels, n_timepoints = X.shape
    if n_timepoints < 2:
        return np.ones(n_channels, dtype=np.float64)
    noise_std = np.empty(n_channels, dtype=np.float64)
    for c in range(n_channels):
        channel_std = 0.0 if is_constant(X[c]) else float(np.std(X[c]))
        if channel_std == 0.0:
            # Avoid division by zero for constant channels or underflow.
            noise_std[c] = 1.0
            continue
        diff = np.diff(X[c])
        mad = float(np.median(np.abs(diff - np.median(diff))))
        # Consistent Gaussian noise std estimator from first differences.
        sigma = 1.4826 * mad / np.sqrt(2.0)
        # Relative floor avoids extreme rescaled values when MAD(diff) == 0.
        noise_std[c] = max(sigma, 1e-4 * channel_std)
    return noise_std


class PELTSegmenter(BaseSegmenter):
    r"""PELT (Pruned Exact Linear Time) changepoint detector.

    Detects an unknown number of changepoints in a time series by minimising
    a penalised cost function via dynamic programming with an exact pruning
    rule [1]_.

    Expected complexity is O(n) only when the number of changepoints grows
    linearly with series length ``n`` (worst-case O(n^2)). Pruning preserves
    optimality over the candidate grid defined by ``jump`` and ``min_size``;
    when ``jump > 1``, optimality holds only over that restricted candidate
    grid, not over all positions.

    Parameters
    ----------
    cost : str, default="l2"
        Cost function for each segment.

        - ``"l2"`` : Sum of squared deviations from the segment mean.
          Detects changes in mean.
        - ``"normal"`` : Negative Gaussian log-likelihood (mean + variance).
          Detects changes in mean and/or variance.

    penalty : str, float, int, or None, default="bic"
        Penalty added for each additional changepoint, where :math:`d` is the
        number of channels and :math:`n` is the series length.

        - ``"bic"`` : Bayesian Information Criterion. With ``cost="l2"``, each
          channel is first standardised by its estimated noise standard
          deviation (``1.4826 * MAD(diff(X_c)) / sqrt(2)``) and the penalty is
          :math:`(d + 1) \log(n)` (:math:`d` segment means plus 1 shared
          location). With ``cost="normal"``, data is unstandardised and the
          penalty is :math:`(2d + 1) \log(n)` (:math:`d` means, :math:`d`
          variances, plus 1 shared location).
        - ``"aic"`` : Akaike Information Criterion.
          With ``cost="l2"``, channels are standardised as for ``"bic"`` and the
          penalty is :math:`2(d + 1)`.
          With ``cost="normal"``, data is unstandardised and the penalty is
          :math:`2(2d + 1)`.
        - ``float`` or ``int`` : Manual penalty value (must be finite and >= 0).
          Applies to the raw, unstandardised segment costs.
        - ``None`` : No penalty (equivalent to 0), applied to raw costs.

    min_size : int, default=2
        Minimum number of observations between consecutive changepoints.
        Must be an integer >= 2.

    jump : int, default=1
        Subsample interval for candidate changepoint positions.
        ``jump=1`` considers every position; ``jump=k`` considers every
        k-th position, restricting optimality to that candidate grid.
        Must be an integer >= 1.

    Notes
    -----
    The implementation uses prefix-sum arrays for O(d) cost evaluation per
    candidate (d = number of channels). Input data is centred per channel
    and cast to float64 before prefix-sum computation to mitigate
    floating-point cancellation.

    For the ``"normal"`` cost, a regularization constant epsilon relative to
    each channel's empirical variance (:math:`\epsilon_c = 10^{-8} \mathrm{Var}(X_c)`)
    is added inside the logarithm to ensure scale invariance and prevent numerical
    issues on constant-value segments (with a fallback to :math:`10^{-8}` if
    channel variance is zero).
    Setting ``min_size >= 10`` is recommended when using ``cost="normal"``
    to prevent spurious short segments resulting from empirical variance
    underestimation.

    References
    ----------
    .. [1] Killick, R., Fearnhead, P. & Eckley, I.A. (2012).
       "Optimal detection of changepoints with a linear computational cost."
       Journal of the American Statistical Association, 107(500), 1590-1598.
       https://doi.org/10.1080/01621459.2012.737745

    Examples
    --------
    >>> from aeon.segmentation import PELTSegmenter
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> X = np.concatenate([rng.normal(0, 1, 100), rng.normal(5, 1, 100)])
    >>> pelt = PELTSegmenter(cost="l2", penalty="bic")
    >>> found_cps = pelt.fit_predict(X)
    """

    _tags = {
        "fit_is_empty": True,
        "capability:multivariate": True,
        "returns_dense": True,
    }

    def __init__(
        self,
        cost: str = "l2",
        penalty="bic",
        min_size: int = 2,
        jump: int = 1,
    ):
        self.cost = cost
        self.penalty = penalty
        self.min_size = min_size
        self.jump = jump
        super().__init__(axis=1, n_segments=None)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Segment *X* using the PELT algorithm.

        Parameters
        ----------
        X : np.ndarray of shape (n_channels, n_timepoints)
            Time series to segment.

        Returns
        -------
        np.ndarray
            Sorted array of changepoint indices.
        """
        self._validate_params()

        n_channels, n_timepoints = X.shape

        if np.isinf(X).any():
            raise ValueError("Input time series X contains infinite values.")

        if n_timepoints < 2 * self.min_size:
            return np.array([], dtype=np.intp)

        # Center per channel and cast to float64 for numerical stability.
        data = X.astype(np.float64)
        data = data - data.mean(axis=1, keepdims=True)

        if (
            self.cost == "l2"
            and isinstance(self.penalty, str)
            and self.penalty in ("bic", "aic")
        ):
            noise_std = _estimate_noise_std(data)
            # Standardising only rescales costs; changepoint indices are unchanged.
            data = data / noise_std[:, np.newaxis]

        data_T = data.T
        S = np.zeros((n_timepoints + 1, n_channels), dtype=np.float64)
        SS = np.zeros((n_timepoints + 1, n_channels), dtype=np.float64)
        np.cumsum(data_T, axis=0, out=S[1:])
        np.cumsum(data_T**2, axis=0, out=SS[1:])

        pen = self._compute_penalty(n_timepoints, n_channels)
        cost_type = 0 if self.cost == "l2" else 1

        if self.cost == "normal":
            eps = np.empty(n_channels, dtype=np.float64)
            for c in range(n_channels):
                chan_var = float(np.var(data[c]))
                eps[c] = 1e-8 * chan_var if chan_var > 0.0 else 1e-8
        else:
            eps = np.zeros(n_channels, dtype=np.float64)

        grid = np.arange(0, n_timepoints + 1, self.jump, dtype=np.int64)
        if grid[-1] != n_timepoints:
            grid = np.append(grid, n_timepoints)

        changepoints = _pelt_dp_loop(S, SS, grid, pen, self.min_size, cost_type, eps)
        return changepoints.astype(np.intp)

    def _compute_penalty(self, n_timepoints: int, n_channels: int) -> float:
        """Compute the penalty value from *self.penalty*.

        Parameters
        ----------
        n_timepoints : int
            Length of the time series.
        n_channels : int
            Number of channels.

        Returns
        -------
        float
            Penalty value (>= 0).
        """
        if self.penalty is None:
            return 0.0
        if not isinstance(self.penalty, str):
            return float(self.penalty)

        # L2 standardises channels (d means + 1 shared location);
        # normal uses unstandardised log-likelihood (2d + 1 parameters).
        n_params = (
            float(n_channels + 1) if self.cost == "l2" else 2.0 * n_channels + 1.0
        )
        if self.penalty == "bic":
            return float(n_params * np.log(n_timepoints))
        return float(2.0 * n_params)

    def _validate_params(self) -> None:
        """Validate constructor parameters.

        Raises
        ------
        ValueError
            If any parameter is out of its valid range.
        """
        valid_costs = ("l2", "normal")
        if self.cost not in valid_costs:
            raise ValueError(
                f"Invalid cost '{self.cost}'. Must be one of {valid_costs}."
            )

        if isinstance(self.penalty, bool):
            raise ValueError(f"penalty cannot be a boolean, got {self.penalty}.")
        if isinstance(self.min_size, bool):
            raise ValueError(f"min_size cannot be a boolean, got {self.min_size}.")
        if isinstance(self.jump, bool):
            raise ValueError(f"jump cannot be a boolean, got {self.jump}.")

        if self.penalty is None:
            pass
        elif isinstance(self.penalty, str):
            valid_penalties = ("bic", "aic")
            if self.penalty not in valid_penalties:
                raise ValueError(
                    f"Invalid penalty '{self.penalty}'. "
                    f"Must be one of {valid_penalties}, None, or a non-negative number."
                )
        elif isinstance(self.penalty, (int, float, np.number)):
            if not np.isfinite(self.penalty):
                raise ValueError(f"penalty must be finite, got {self.penalty}.")
            if self.penalty < 0:
                raise ValueError(
                    f"Manual penalty must be a non-negative number, got {self.penalty}."
                )
        else:
            raise ValueError(
                f"Manual penalty must be a non-negative number, string, or None, "
                f"got {self.penalty}."
            )

        if not isinstance(self.min_size, (int, np.integer)) or self.min_size < 2:
            raise ValueError(f"min_size must be an integer >= 2, got {self.min_size}.")

        if not isinstance(self.jump, (int, np.integer)) or self.jump < 1:
            raise ValueError(f"jump must be an integer >= 1, got {self.jump}.")

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests.
            If no special parameters are defined for a value, will return
            ``"default"`` set.

        Returns
        -------
        params : dict or list of dict
            Parameters to create testing instances of the class.
            Each dict are parameters to construct an "interesting" test
            instance, i.e., ``MyClass(**params)`` or
            ``MyClass(**params[i])`` creates a valid test instance.
        """
        params1 = {"cost": "l2", "penalty": "bic", "min_size": 2}
        params2 = {"cost": "normal", "penalty": 10.0, "min_size": 3, "jump": 2}
        return [params1, params2]
