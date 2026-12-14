"""PULSAR: Pooled mUlti-scaLe Summaries from rAndomized inteRvals."""

__maintainer__ = []
__all__ = ["PULSARTransformer"]

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from sklearn.utils import check_random_state

from aeon.transformations.collection import (
    ARCoefficientTransformer,
    BaseCollectionTransformer,
    PeriodogramTransformer,
)
from aeon.utils.numba.general import first_order_differences_3d
from aeon.utils.numba.stats import (
    count_above_mean,
    count_mean_crossing,
    mean,
    numba_max,
    numba_min,
    slope,
    std,
)
from aeon.utils.validation import check_n_jobs

_REPRESENTATIONS = ("original", "derivative", "periodogram", "autoregressive")
_LOCAL_STATISTICS = ("mean", "std", "slope", "min", "max", "iqr", "median")
_POOLING_OPERATORS = (
    "mean",
    "median",
    "std",
    "min",
    "max",
    "iqr",
    "slope",
    "mean_crossings",
    "above_mean",
)


class PULSARTransformer(BaseCollectionTransformer):
    """PULSAR interval transform.

    Pooled mUlti-scaLe Summaries from rAndomized inteRvals (PULSAR) [1]_ builds
    higher-order interval features: summaries of sequences of local statistics.

    For each channel and each series representation (by default the original
    series, its first order differences, its periodogram and its autoregressive
    coefficients):

    1. All intervals of every length in ``interval_lengths`` and every power of two
       dilation up to ``max_dilation`` are extracted with a sliding window of step
       one. Local statistics (e.g. mean, standard deviation, slope) are computed on
       each interval, giving one sequence of local statistics for each
       (length, dilation, statistic) triplet.
    2. Each sequence is split into ``2 ** d`` contiguous partitions for every level
       ``d`` in ``[0, depth - 1]``. Every pooling operator is applied to the single
       partition of level 0 (global features). For each partition of the finer
       levels, ``n_pooling_operators`` pooling operators are drawn at random.
    3. All global features are kept. The features from the finer levels, together
       with the raw values of each representation, are candidates for a supervised
       selection: the ``selection_ratio`` fraction of them with the highest Fisher
       score on the training data is kept.

    Only the selected features are computed in ``transform``.

    Parameters
    ----------
    representations : list of str or None, default=None
        Series representations to extract features from, any of ``"original"``,
        ``"derivative"``, ``"periodogram"`` and ``"autoregressive"``. If None, all
        four are used.
    interval_lengths : list of int or None, default=None
        Lengths (number of points) of the intervals, each at least 2. If None,
        ``[7, 9, 11]`` is used. Lengths longer than a representation are skipped
        for that representation.
    max_dilation : int or None, default=16
        Largest dilation used. The dilations are the powers of two up to the
        smallest of ``max_dilation`` and the largest dilation that fits in the
        representation. If None, only the latter bound applies.
    local_statistics : list of str or None, default=None
        Statistics computed on each interval, any of ``"mean"``, ``"std"``,
        ``"slope"``, ``"min"``, ``"max"``, ``"iqr"`` and ``"median"``. If None,
        all seven are used.
    pooling_operators : list of str or None, default=None
        Operators used to summarise the partitions of the local statistic
        sequences, any of ``"mean"``, ``"median"``, ``"std"``, ``"min"``,
        ``"max"``, ``"iqr"``, ``"slope"``, ``"mean_crossings"`` and
        ``"above_mean"``. If None, all nine are used.
    depth : int, default=4
        Number of levels of the hierarchical partitioning. Level ``d`` splits each
        local statistic sequence into ``2 ** d`` partitions. ``depth=1`` only
        keeps the global features.
    n_pooling_operators : int, default=6
        Number of pooling operators drawn at random for each partition of the
        levels finer than 0.
    selection_ratio : float, default=0.4
        Fraction of the candidate features (finer level features and raw values of
        the representations) kept by the Fisher score selection, in ``[0, 1]``.
    quantile_method : {"exact", "histogram"}, default="exact"
        How the ``"median"`` and ``"iqr"`` local statistics and pooling operators
        are computed. ``"exact"`` interpolates linearly between sorted values, as
        numpy does. ``"histogram"`` uses the midpoint of the bin of a 64 bin
        histogram, as in the original implementation.
    random_state : None, int or instance of RandomState, default=None
        Seed or RandomState object used for random number generation.
        If random_state is None, use the RandomState singleton used by np.random.
        If random_state is an int, use a new RandomState instance seeded with seed.
    n_jobs : int, default=1
        The number of threads used to compute the features. ``-1`` means using all
        processors.

    Attributes
    ----------
    n_features_out_ : int
        The number of features returned by ``transform``.
    feature_info_ : list of dict
        Description of each output feature, in the order of the output columns.
        Pooled features have the keys ``channel``, ``representation``,
        ``interval_length``, ``dilation``, ``local_statistic``,
        ``pooling_operator``, ``level``, ``start`` and ``end`` (the partition of
        the local statistic sequence, end excluded). Raw value features have the
        keys ``channel``, ``representation`` and ``index``.

    See Also
    --------
    PULSARClassifier

    Notes
    -----
    Original code: https://github.com/stevcabello/PULSAR

    The original implementation approximates the median and interquartile range
    with a histogram. This implementation computes them exactly by default, see
    ``quantile_method``. Multivariate series are handled by extracting features from
    every channel independently.

    References
    ----------
    .. [1] Cabello, N. and Kulik, L., 2025. PULSAR: Advancing Interval-Based Time
        Series Classification to State-of-the-Art Performance. IEEE International
        Conference on Data Mining (ICDM).

    Examples
    --------
    >>> from aeon.transformations.collection.interval_based import PULSARTransformer
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(n_cases=10, n_channels=1, n_timepoints=30,
    ...                              return_y=True, random_state=0)
    >>> pulsar = PULSARTransformer(random_state=0)
    >>> Xt = pulsar.fit_transform(X, y)
    >>> Xt.shape[0]
    10
    """

    _tags = {
        "output_data_type": "Tabular",
        "capability:multivariate": True,
        "capability:multithreading": True,
        "requires_y": True,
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
        self.random_state = random_state
        self.n_jobs = n_jobs

        super().__init__()

    def _fit(self, X, y):
        self._fit_transform(X, y)
        return self

    def _fit_transform(self, X, y):
        self._validate_params()
        rng = check_random_state(self.random_state)
        _, y_int = np.unique(y, return_inverse=True)

        prev_threads = get_num_threads()
        set_num_threads(self._n_jobs)
        try:
            blocks = self._candidate_blocks(X, rng)
        finally:
            set_num_threads(prev_threads)

        candidates = np.hstack([b[2] for b in blocks])
        n_selected = int(self.selection_ratio * candidates.shape[1])
        scores = _fisher_scores(candidates, y_int)
        is_selected = np.zeros(candidates.shape[1], dtype=bool)
        is_selected[np.argsort(-scores, kind="stable")[:n_selected]] = True

        # Keep all global features and the selected candidates of each block.
        self._specs = {}
        self._raw_indices = {}
        output = []
        position = 0
        for key, glob, cand, glob_specs, cand_specs in blocks:
            mask = is_selected[position : position + cand.shape[1]]
            position += cand.shape[1]
            if glob is None:
                self._raw_indices[key] = np.flatnonzero(mask)
                output.append(cand[:, mask])
            else:
                self._specs[key] = np.vstack((glob_specs, cand_specs[mask]))
                output.extend((glob, cand[:, mask]))

        Xt = np.hstack(output)
        self.feature_info_ = self._output_info()
        self.n_features_out_ = Xt.shape[1]
        return Xt

    def _candidate_blocks(self, X, rng):
        """Compute the global and candidate features of every block.

        Each block is (key, global features, candidate features, global specs,
        candidate specs) for a (channel, representation, length, dilation) key, or
        (key, None, raw values, None, None) for the raw values of a
        (channel, representation) key. Specs are rows of
        (statistic, start, end, operator, level).
        """
        blocks = []
        self._representation_lengths = {}
        for c, r, Z in self._representations(X):
            self._representation_lengths[r] = Z.shape[1]
            for length, dilation in _interval_configurations(
                Z.shape[1], self._interval_lengths, self.max_dilation
            ):
                specs = self._draw_specs(Z.shape[1] - (length - 1) * dilation, rng)
                if specs.shape[0] == 0:
                    continue
                features = self._pool(Z, length, dilation, specs)
                is_global = specs[:, 4] == 0
                blocks.append(
                    (
                        (c, r, length, dilation),
                        features[:, is_global],
                        features[:, ~is_global],
                        specs[is_global],
                        specs[~is_global],
                    )
                )
            blocks.append(((c, r), None, Z.astype(np.float32), None, None))
        return blocks

    def _transform(self, X, y=None):
        prev_threads = get_num_threads()
        set_num_threads(self._n_jobs)
        features = []
        try:
            for c, r, Z in self._representations(X):
                for key, specs in self._specs.items():
                    if key[:2] != (c, r) or specs.shape[0] == 0:
                        continue
                    features.append(self._pool(Z, key[2], key[3], specs))
                features.append(Z[:, self._raw_indices[(c, r)]].astype(np.float32))
        finally:
            set_num_threads(prev_threads)
        return np.hstack(features)

    def _validate_params(self):
        self._n_jobs = check_n_jobs(self.n_jobs)
        self._representation_names = _check_names(
            self.representations, _REPRESENTATIONS, "representations"
        )
        self._local_statistic_names = _check_names(
            self.local_statistics, _LOCAL_STATISTICS, "local_statistics"
        )
        self._pooling_operator_names = _check_names(
            self.pooling_operators, _POOLING_OPERATORS, "pooling_operators"
        )
        self._interval_lengths = (
            [7, 9, 11] if self.interval_lengths is None else self.interval_lengths
        )
        if any(int(length) < 2 for length in self._interval_lengths):
            raise ValueError("interval_lengths must all be at least 2.")
        if self.max_dilation is not None and self.max_dilation < 1:
            raise ValueError("max_dilation must be None or at least 1.")
        if self.depth < 1:
            raise ValueError("depth must be at least 1.")
        if self.n_pooling_operators < 1:
            raise ValueError("n_pooling_operators must be at least 1.")
        if not 0 <= self.selection_ratio <= 1:
            raise ValueError("selection_ratio must be in [0, 1].")
        if self.quantile_method not in ("exact", "histogram"):
            raise ValueError('quantile_method must be "exact" or "histogram".')
        self._local_statistic_ids = np.array(
            [_LOCAL_STATISTICS.index(s) for s in self._local_statistic_names],
            dtype=np.int64,
        )
        self._pooling_operator_ids = np.array(
            [_POOLING_OPERATORS.index(p) for p in self._pooling_operator_names],
            dtype=np.int64,
        )

    def _representations(self, X, compute=True):
        """Yield (channel, representation name, 2D array) for each pair.

        With ``compute=False``, the arrays are None, which gives the iteration
        order without computing the representations.
        """
        if not compute:
            for c in range(self._n_channels):
                for r in self._representation_names:
                    yield c, r, None
            return

        transformed = {}
        for r in self._representation_names:
            if r == "original":
                Xr = X
            elif r == "derivative":
                Xr = first_order_differences_3d(X)
            elif r == "periodogram":
                Xr = PeriodogramTransformer(pad_series=False).fit_transform(X)
            else:
                lags = int(12 * (X.shape[2] / 100.0) ** 0.25)
                Xr = ARCoefficientTransformer(
                    order=lags, min_values=1, replace_nan=True
                ).fit_transform(X)
            transformed[r] = np.asarray(Xr, dtype=np.float64)

        self._n_channels = X.shape[1]
        for c in range(X.shape[1]):
            for r in self._representation_names:
                yield c, r, np.ascontiguousarray(transformed[r][:, c, :])

    def _draw_specs(self, n_segments, rng):
        """Draw the (statistic, start, end, operator, level) rows for one config."""
        n_levels = min(self.depth, int(np.log2(n_segments)) + 1)
        n_ops = len(self._pooling_operator_ids)
        n_draw = min(self.n_pooling_operators, n_ops)
        specs = []
        for level in range(n_levels):
            for start, end in _partitions(n_segments, 2**level):
                if end - start == 1:
                    continue
                if level == 0:
                    ops = self._pooling_operator_ids
                else:
                    ops = self._pooling_operator_ids[
                        np.sort(rng.choice(n_ops, n_draw, replace=False))
                    ]
                for s in self._local_statistic_ids:
                    for o in ops:
                        specs.append((s, start, end, o, level))
        return np.array(specs, dtype=np.int64).reshape(-1, 5)

    def _pool(self, Z, length, dilation, specs):
        stat_mask = np.zeros(len(_LOCAL_STATISTICS), dtype=np.bool_)
        stat_mask[np.unique(specs[:, 0])] = True
        histogram = self.quantile_method == "histogram"
        V = _local_statistic_sequences(Z, length, dilation, stat_mask, histogram)
        return _pool_partitions(V, specs, histogram)

    def _pooled_info(self, c, r, length, dilation, spec):
        return {
            "channel": c,
            "representation": r,
            "interval_length": int(length),
            "dilation": int(dilation),
            "local_statistic": _LOCAL_STATISTICS[spec[0]],
            "pooling_operator": _POOLING_OPERATORS[spec[3]],
            "level": int(spec[4]),
            "start": int(spec[1]),
            "end": int(spec[2]),
        }

    def _output_info(self):
        info = []
        for c, r, _ in self._representations(None, compute=False):
            for key, specs in self._specs.items():
                if key[:2] != (c, r):
                    continue
                info.extend(
                    self._pooled_info(c, r, key[2], key[3], spec) for spec in specs
                )
            info.extend(
                {"channel": c, "representation": r, "index": int(i)}
                for i in self._raw_indices[(c, r)]
            )
        return info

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
            "random_state": 0,
        }


def _check_names(names, allowed, parameter):
    if names is None:
        return list(allowed)
    names = list(names)
    unknown = [n for n in names if n not in allowed]
    if unknown or len(names) == 0:
        raise ValueError(
            f"{parameter} must be a non-empty list of values in {allowed}, got {names}."
        )
    return names


def _interval_configurations(n_timepoints, interval_lengths, max_dilation):
    """Return the valid (length, dilation) pairs for a series length."""
    configs = []
    for length in interval_lengths:
        length = int(length)
        if length > n_timepoints:
            continue
        max_possible = max((n_timepoints - 1) // (length - 1), 1)
        largest = (
            max_possible if max_dilation is None else min(max_possible, max_dilation)
        )
        dilation = 1
        while dilation <= largest:
            configs.append((length, dilation))
            dilation *= 2
    return configs


def _partitions(n_segments, n_parts):
    """Split range(n_segments) into n_parts contiguous, nearly equal blocks."""
    size, remainder = divmod(n_segments, n_parts)
    partitions = []
    start = 0
    for i in range(n_parts):
        end = start + size + (1 if i < remainder else 0)
        partitions.append((start, end))
        start = end
    return partitions


def _fisher_scores(X, y):
    """Fisher score of each column of X for integer class labels y."""
    X = X.astype(np.float64)
    overall_mean = X.mean(axis=0)
    numerator = np.zeros(X.shape[1])
    denominator = np.zeros(X.shape[1])
    for k in np.unique(y):
        Xk = X[y == k]
        n_k = Xk.shape[0]
        mean_k = Xk.mean(axis=0)
        std_k = np.maximum(Xk.std(axis=0), 1e-6)
        numerator += n_k * (mean_k - overall_mean) ** 2
        denominator += n_k * std_k**2
    return numerator / denominator


_N_HISTOGRAM_BINS = 64


@njit(cache=True)
def _quantile_sorted(x, q):
    """Linearly interpolated quantile of a sorted 1D array (numpy default)."""
    position = q * (x.shape[0] - 1)
    lower = int(np.floor(position))
    upper = min(lower + 1, x.shape[0] - 1)
    return x[lower] + (position - lower) * (x[upper] - x[lower])


@njit(cache=True)
def _quartiles(x, buffer, hist, histogram):
    """First quartile, median and third quartile of a 1D array.

    ``buffer`` (at least as long as ``x``) and ``hist`` are work arrays, so that no
    memory is allocated. If ``histogram`` is False, the quartiles are exact and
    linearly interpolated, as in numpy. If True, they are approximated by the
    midpoint of the bin of a ``hist.shape[0]`` bin histogram where the cumulative
    count first reaches the quartile, as in the original PULSAR implementation.
    """
    n = x.shape[0]
    if not histogram:
        sorted_x = buffer[:n]
        sorted_x[:] = x
        sorted_x.sort()
        return (
            _quantile_sorted(sorted_x, 0.25),
            _quantile_sorted(sorted_x, 0.5),
            _quantile_sorted(sorted_x, 0.75),
        )

    lowest = x[0]
    highest = x[0]
    for v in x:
        if v < lowest:
            lowest = v
        if v > highest:
            highest = v
    if highest == lowest:
        return lowest, lowest, lowest

    n_bins = hist.shape[0]
    width = (highest - lowest) / n_bins
    hist[:] = 0
    for v in x:
        b = int((v - lowest) / width)
        hist[min(b, n_bins - 1)] += 1
    q1_bin = -1
    median_bin = -1
    q3_bin = -1
    cumulative = 0
    for b in range(n_bins):
        cumulative += hist[b]
        if q1_bin < 0 and cumulative >= n * 0.25:
            q1_bin = b
        if median_bin < 0 and cumulative >= n * 0.5:
            median_bin = b
        if q3_bin < 0 and cumulative >= n * 0.75:
            q3_bin = b
            break
    return (
        lowest + (q1_bin + 0.5) * width,
        lowest + (median_bin + 0.5) * width,
        lowest + (q3_bin + 0.5) * width,
    )


@njit(cache=True, parallel=True)
def _local_statistic_sequences(Z, length, dilation, stat_mask, histogram):
    """Compute the local statistics of all dilated sliding intervals.

    Returns an array of shape (n_cases, n_statistics, n_segments). Statistics not
    in ``stat_mask`` are left at zero. Statistic order: mean, std, slope, min, max,
    iqr, median. ``histogram`` selects approximate median and IQR.
    """
    n_cases, n_timepoints = Z.shape
    n_segments = n_timepoints - (length - 1) * dilation
    V = np.zeros((n_cases, 7, n_segments))
    need_quartiles = stat_mask[5] or stat_mask[6]

    # Constant parts of the least squares slope.
    sum_t = 0.0
    sum_tt = 0.0
    for t in range(length):
        sum_t += t
        sum_tt += t * t
    slope_denominator = sum_t * sum_t - length * sum_tt

    for i in prange(n_cases):
        window = np.empty(length)
        buffer = np.empty(length)
        hist = np.zeros(_N_HISTOGRAM_BINS, dtype=np.int64)
        for j in range(n_segments):
            total = 0.0
            total_t = 0.0
            lowest = Z[i, j]
            highest = Z[i, j]
            for t in range(length):
                v = Z[i, j + t * dilation]
                window[t] = v
                total += v
                total_t += t * v
                if v < lowest:
                    lowest = v
                if v > highest:
                    highest = v
            m = total / length
            V[i, 0, j] = m
            if stat_mask[1]:
                squares = 0.0
                for t in range(length):
                    squares += (window[t] - m) ** 2
                V[i, 1, j] = (squares / length) ** 0.5
            if stat_mask[2]:
                V[i, 2, j] = (sum_t * total - length * total_t) / slope_denominator
            V[i, 3, j] = lowest
            V[i, 4, j] = highest
            if need_quartiles:
                q1, med, q3 = _quartiles(window, buffer, hist, histogram)
                V[i, 5, j] = q3 - q1
                V[i, 6, j] = med
    return V


@njit(cache=True, parallel=True)
def _pool_partitions(V, specs, histogram):
    """Apply each (statistic, start, end, operator, level) spec to V.

    Operator order: mean, median, std, min, max, iqr, slope, mean crossings,
    count above mean. ``histogram`` selects approximate median and IQR.
    """
    n_cases = V.shape[0]
    n_specs = specs.shape[0]
    out = np.empty((n_cases, n_specs), dtype=np.float32)
    for i in prange(n_cases):
        buffer = np.empty(V.shape[2])
        hist = np.zeros(_N_HISTOGRAM_BINS, dtype=np.int64)
        for f in range(n_specs):
            x = V[i, specs[f, 0], specs[f, 1] : specs[f, 2]]
            operator = specs[f, 3]
            if operator == 0:
                out[i, f] = mean(x)
            elif operator == 1:
                out[i, f] = _quartiles(x, buffer, hist, histogram)[1]
            elif operator == 2:
                out[i, f] = std(x)
            elif operator == 3:
                out[i, f] = numba_min(x)
            elif operator == 4:
                out[i, f] = numba_max(x)
            elif operator == 5:
                q1, _, q3 = _quartiles(x, buffer, hist, histogram)
                out[i, f] = q3 - q1
            elif operator == 6:
                out[i, f] = slope(x)
            elif operator == 7:
                out[i, f] = count_mean_crossing(x)
            else:
                out[i, f] = count_above_mean(x)
    return out
