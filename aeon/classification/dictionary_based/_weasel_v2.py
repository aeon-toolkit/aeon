"""WEASEL 2.0 classifier.

A Random Dilated Dictionary Transform for Fast, Accurate and Constrained Memory
Time Series Classification.

"""

__maintainer__ = []
__all__ = ["WEASEL_V2", "WEASELTransformerV2"]

import math

import numpy as np
from joblib import Parallel, delayed
from numba import njit, prange
from scipy import special
from scipy.sparse import hstack, issparse
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils import check_random_state

from aeon.classification.base import BaseClassifier
from aeon.transformations.collection.dictionary_based import SFAFast
from aeon.transformations.collection.dictionary_based._sfa_fast import (
    _binning_dft,
    _dilation,
    _mft,
    create_bag_feature_selection,
    create_bag_transform,
    create_dict,
    create_feature_names,
    generate_words,
)
from aeon.utils.validation import check_n_jobs

# some constants on input parameters for WEASEL v2
SWITCH_SMALL_INSTANCES = 250
SWITCH_MEDIUM_LENGTH = 100

ENSEMBLE_SIZE_SMALL = 50
ENSEMBLE_SIZE_MEDIUM = 100
ENSEMBLE_SIZE_LARGE = 150

MAX_WINDOW_SMALL = 24
MAX_WINDOW_MEDIUM = 44
MAX_WINDOW_LARGE = 84

# WEASEL 2.0 always uses a fixed alphabet size of 2 (never dynamic per-letter
# allocation), but generate_words still expects per-letter arrays.
_ALPHABET_SIZE = 2
_LETTER_BITS_PER_POSITION = int(math.ceil(math.log2(_ALPHABET_SIZE)))

# Words below this value are counted with a lookup array instead of a dictionary.
_MAX_LOOKUP_WORD = 2**24


def _letter_bits_array(word_length_actual):
    """Per-letter bit-width array expected by ``generate_words``."""
    return np.full(word_length_actual, _LETTER_BITS_PER_POSITION, dtype=np.uint32)


def _inverse_sqrt_win_size(window_size):
    """Return 1.0 (always, for WEASEL 2.0's lower_bounding settings)."""
    return 1.0


def _dft_length_for(window_size, norm):
    """Full (pre-support-truncation) DFT length used for variance estimation."""
    offset = 2 if norm else 0
    dft_length = window_size - offset
    return dft_length + dft_length % 2


def _draw_ensemble_configs(
    ensemble_size,
    window_sizes,
    n_timepoints,
    word_lengths,
    norm_options,
    binning_strategies,
    random_state,
):
    """Replicate ``_parallel_fit``'s per-member draws exactly.

    Same order, including the value-constant ``alphabet_size`` draw, to keep the RNG
    stream in sync.
    """
    configs = []
    for i in range(ensemble_size):
        rng = check_random_state(None if random_state is None else random_state + i)
        window_size = int(rng.choice(window_sizes))
        dilation = int(
            max(
                1,
                np.int32(
                    2 ** rng.uniform(0, np.log2((n_timepoints - 1) / (window_size - 1)))
                ),
            )
        )
        _alphabet_size = rng.choice([_ALPHABET_SIZE])  # noqa: F841 -- RNG parity only
        word_length = int(min(window_size - 2, rng.choice(word_lengths)))
        norm = bool(rng.choice(norm_options))
        binning_strategy = str(rng.choice(binning_strategies))
        configs.append(
            dict(
                i=i,
                window_size=window_size,
                dilation=dilation,
                norm=norm,
                word_length=word_length,
                binning_strategy=binning_strategy,
            )
        )
    return configs


def _chi2_class_stats(y):
    """Compute the part of sklearn's ``chi2`` that depends on ``y`` only."""
    Y = LabelBinarizer(sparse_output=True).fit_transform(y)
    if Y.shape[1] == 1:
        Y = Y.toarray()
        Y = np.append(1 - Y, Y, axis=1)
    class_prob = Y.mean(axis=0).reshape(1, -1)
    Y = Y.toarray() if issparse(Y) else Y
    return np.ascontiguousarray(Y.T, dtype=np.float64), class_prob


def _chi2_pvalues(bag, class_stats):
    """Return the p-values of sklearn's ``chi2(bag, y)``, bit for bit.

    Same operations as sklearn's ``chi2`` and ``_chisquare``, without the input
    validation and the binarization of ``y`` at every call. The observed counts are
    integers, so they are exact in float64 however the product is computed.
    """
    Yt, class_prob = class_stats
    X = bag.astype(np.float64)
    chisq = Yt @ X
    expected = np.dot(class_prob.T, X.sum(axis=0).reshape(1, -1))
    chisq -= expected
    chisq **= 2
    with np.errstate(invalid="ignore"):
        chisq /= expected
    return special.chdtrc(len(Yt) - 1, chisq.sum(axis=0))


@njit(cache=True, nogil=True)
def _feature_name_set(words):
    """Return the same set as ``create_feature_names(words)``, faster.

    Adding a word that is already in a set leaves the set unchanged, so adding each
    distinct word once, in order of first occurrence, builds the same set, with the
    same iteration order.
    """
    seen = np.zeros(int(words.max()) + 1, dtype=np.bool_)
    feature_names = set()
    for t_words in words:
        for t_word in t_words:
            if not seen[t_word]:
                seen[t_word] = True
                feature_names.add(t_word)
    return feature_names


def _feature_names(words):
    if words.size > 0 and words.max() < _MAX_LOOKUP_WORD:
        return np.array(list(_feature_name_set(words)))
    return np.array(list(create_feature_names(words)))


@njit(cache=True, nogil=True, parallel=True)
def _count_words(words, feature_names):
    """Count the occurrences of ``feature_names[k]`` in each row into column k."""
    max_name = feature_names.max()
    lookup = np.full(max_name + 1, -1, dtype=np.int64)
    for k in range(len(feature_names)):
        lookup[feature_names[k]] = k
    bag = np.zeros((words.shape[0], len(feature_names)), dtype=np.uint32)
    for j in prange(words.shape[0]):
        for word in words[j]:
            if word <= max_name and lookup[word] >= 0:
                bag[j, lookup[word]] += 1
    return bag


def _bag_of_words(words, feature_names, X_index, fit):
    """Bag of words of ``words`` over ``feature_names``, in that column order."""
    if len(feature_names) == 0:
        return np.zeros((words.shape[0], 0), dtype=np.uint32)
    if feature_names.max() < _MAX_LOOKUP_WORD:
        return _count_words(words, feature_names)
    idx = np.arange(len(feature_names), dtype=np.uint32)
    if fit:
        return create_bag_feature_selection(
            X_index, words.shape[0], idx, feature_names, words, False
        )[0]
    relevant_features = create_dict(feature_names, idx)
    return create_bag_transform(
        X_index, len(feature_names), "chi2_top_k", relevant_features, words, False
    )[0]


@njit(fastmath={"contract"}, cache=True, parallel=True)
def _sorted_rounded_columns(dft):
    """Return the sorted columns of ``np.round(dft, 2)``, as ``mcb`` computes them."""
    dft = np.round(dft, 2)
    columns = np.empty((dft.shape[1], dft.shape[0]))
    for letter in prange(dft.shape[1]):
        columns[letter] = np.sort(dft[:, letter])
    return columns


@njit(fastmath={"contract"}, cache=True)
def _breakpoints(columns, equi_depth):
    """Return the breakpoints of ``mcb`` for an alphabet of size 2.

    ``columns`` is the output of ``_sorted_rounded_columns``, which is shared by
    both binning strategies.
    """
    breakpoints = np.full(
        (columns.shape[0], _ALPHABET_SIZE), np.finfo(np.float32).max, dtype=np.float32
    )
    for letter in range(columns.shape[0]):
        column = columns[letter]
        if equi_depth:
            bin_index = 0 + columns.shape[1] / _ALPHABET_SIZE
            breakpoints[letter, 0] = column[int(bin_index)]
        else:
            target_bin_width = (column[-1] - column[0]) / _ALPHABET_SIZE
            breakpoints[letter, 0] = (0 + 1) * target_bin_width + column[0]
    return breakpoints


class _GroupedWeaselEnsemble:
    """Ensemble-sharing implementation of WEASEL 2.0's ``chi2_top_k`` path.

    Ensemble members' randomly-drawn configs collide often enough that sharing work
    across them pays off. Reuses aeon's existing numba kernels unchanged, at three cache
    levels:

    L1 ``(window_size, dilation, norm, first_difference)``: the variance pass
    (``_binning_dft``) used to pick ``support``.

    L2 ``(..., word_length)``: ``support`` plus the sliding Fourier transform
    (``_mft``).

    L3 ``(..., binning_strategy)``: breakpoints, words, and the fully assembled,
    feature-selected bag-of-words block itself. The sorted columns from which the
    breakpoints are taken are shared at L2.

    L1 groups share no state and are processed in parallel with ``n_jobs`` threads.

    Bit-identical to running independent ``SFAFast`` instances through ``_parallel_fit``
    for the same ``random_state``, for any ``n_jobs``. Only supports
    ``feature_selection="chi2_top_k"``; other settings keep using the original
    ``_parallel_fit`` path.
    """

    def __init__(
        self,
        ensemble_size,
        window_sizes,
        norm_options,
        word_lengths,
        binning_strategies,
        use_first_differences,
        max_feature_count,
        random_state,
        n_jobs=1,
    ):
        self.ensemble_size = ensemble_size
        self.window_sizes = window_sizes
        self.norm_options = norm_options
        self.word_lengths = word_lengths
        self.binning_strategies = binning_strategies
        self.use_first_differences = use_first_differences
        # per-member cap, matching _parallel_fit's own division
        self.max_feature_count = max_feature_count // ensemble_size
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.configs = None
        self._l3_cache_fit = {}  # fit artifacts needed at transform time

    def _group_members(self):
        """Group ``(member, first_difference)`` slots by their L1 key."""
        members_by_l1 = {}
        for cfg in self.configs:
            for first_difference in self.use_first_differences:
                ws, d, norm = cfg["window_size"], cfg["dilation"], cfg["norm"]
                l1_key = (ws, d, norm, first_difference)
                members_by_l1.setdefault(l1_key, []).append(
                    (cfg["i"], cfg["word_length"], cfg["binning_strategy"])
                )
        # Largest groups first, for better load balancing when n_jobs > 1.
        return sorted(members_by_l1.items(), key=lambda kv: -len(kv[1]))

    def _concatenate(self, member_blocks):
        ordered_blocks = [
            member_blocks[(cfg["i"], first_difference)]
            for cfg in self.configs
            for first_difference in self.use_first_differences
        ]
        return np.concatenate(ordered_blocks, axis=1)

    def fit_transform(self, X, y):
        self.configs = _draw_ensemble_configs(
            self.ensemble_size,
            self.window_sizes,
            X.shape[-1],
            self.word_lengths,
            self.norm_options,
            self.binning_strategies,
            self.random_state,
        )
        class_stats = _chi2_class_stats(y)
        # L1 groups share no state, so they can run in parallel; each group's
        # large arrays are freed when its task returns.
        results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._fit_group)(X, class_stats, l1_key, members)
            for l1_key, members in self._group_members()
        )
        member_blocks = {}
        self._l3_cache_fit = {}
        for blocks, fit_info in results:
            member_blocks.update(blocks)
            self._l3_cache_fit.update(fit_info)
        return self._concatenate(member_blocks)

    def transform(self, X):
        """Transform held-out X using breakpoints/features cached at fit."""
        results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._transform_group)(X, l1_key, members)
            for l1_key, members in self._group_members()
        )
        member_blocks = {}
        for blocks in results:
            member_blocks.update(blocks)
        return self._concatenate(member_blocks)

    def _fit_group(self, X, class_stats, l1_key, members):
        ws, d, norm, first_difference = l1_key
        X2, X_index = _dilation(X, d, first_difference)
        dft_var_input = _binning_dft(
            X2,
            ws,
            X2.shape[-1],
            _dft_length_for(ws, norm),
            norm,
            _inverse_sqrt_win_size(ws),
            True,
        )
        dft_variance = np.var(dft_var_input, axis=0)

        l2_cache = {}
        l3_cache = {}
        member_blocks = {}
        fit_info = {}
        for i, wl, bstrat in members:
            full_key = (ws, d, norm, wl, bstrat, first_difference)
            if full_key in l3_cache:
                member_blocks[(i, first_difference)] = l3_cache[full_key]
                continue

            if wl not in l2_cache:
                word_length_actual = wl + wl % 2
                support = np.sort(np.argsort(-dft_variance)[:word_length_actual])
                # mirrors SFAFast._binning(): shrink dft_length to fit the
                # selected support before _mft
                dft_length_truncated = int(np.max(support)) + 1
                dft_length_truncated += dft_length_truncated % 2
                dfts = _mft(
                    X2,
                    ws,
                    dft_length_truncated,
                    norm,
                    support,
                    False,
                    True,
                    _inverse_sqrt_win_size(ws),
                    True,
                )
                # breakpoints are fit from the _binning_dft sample, not from
                # _mft's output (matches SFAFast._binning()).
                columns = _sorted_rounded_columns(dft_var_input[:, support])
                l2_cache[wl] = (support, dfts, word_length_actual, columns)
            support, dfts, word_length_actual, columns = l2_cache[wl]

            breakpoints = _breakpoints(columns, bstrat == "equi-depth")
            words = generate_words(
                dfts,
                False,
                False,
                ws,
                breakpoints,
                word_length_actual,
                _letter_bits_array(word_length_actual),
            )

            feature_names = _feature_names(words)
            bag_of_words = _bag_of_words(words, feature_names, X_index, fit=True)
            p = _chi2_pvalues(bag_of_words, class_stats)
            sel_idx = np.argsort(p)[: self.max_feature_count]
            bag_of_words = bag_of_words[:, sel_idx]

            l3_cache[full_key] = bag_of_words
            member_blocks[(i, first_difference)] = bag_of_words
            fit_info[full_key] = dict(
                breakpoints=breakpoints,
                word_length_actual=word_length_actual,
                feature_names=feature_names[sel_idx],
                support=support,
            )
        return member_blocks, fit_info

    def _transform_group(self, X, l1_key, members):
        ws, d, norm, first_difference = l1_key
        X2, X_index = _dilation(X, d, first_difference)

        mft_cache = {}
        words_cache = {}
        member_blocks = {}
        for i, wl, bstrat in members:
            full_key = (ws, d, norm, wl, bstrat, first_difference)
            if full_key in words_cache:
                member_blocks[(i, first_difference)] = words_cache[full_key]
                continue

            fit_info = self._l3_cache_fit[full_key]
            support = fit_info["support"]
            word_length_actual = fit_info["word_length_actual"]

            mft_key = tuple(support.tolist())
            if mft_key not in mft_cache:
                dft_length_truncated = int(np.max(support)) + 1
                dft_length_truncated += dft_length_truncated % 2
                mft_cache[mft_key] = _mft(
                    X2,
                    ws,
                    dft_length_truncated,
                    norm,
                    support,
                    False,
                    True,
                    _inverse_sqrt_win_size(ws),
                    True,
                )
            dfts = mft_cache[mft_key]

            words = generate_words(
                dfts,
                False,
                False,
                ws,
                fit_info["breakpoints"],
                word_length_actual,
                _letter_bits_array(word_length_actual),
            )
            bag = _bag_of_words(words, fit_info["feature_names"], X_index, fit=False)
            words_cache[full_key] = bag
            member_blocks[(i, first_difference)] = bag
        return member_blocks


class WEASEL_V2(BaseClassifier):
    """
    Word Extraction for Time Series Classification (WEASEL) v2.0.

    Overview: Input 'n' series length 'm'
    WEASEL is a dictionary classifier that builds a bag-of-patterns using SFA
    for different window lengths and learns a logistic regression classifier
    on this bag.

    WEASEL 2.0 has three key parameters that are automatically set based on the
    length of the time series:
    (1) Minimal window length: Typically defaulted to 4
    (2) Maximal window length: Typically chosen from
        24, 44 or 84 depending on the time series length.
    (3) Ensemble size: Typically chosen from 50, 100, 150, to derive
        a feature vector of roughly 20k up to 70k features
        (distinct words).

    From the other parameters passed, WEASEL chosen random values for each set
    of configurations. E.g. for each of 150 configurations, a random value is chosen
    from the below options.

    Parameters
    ----------
    min_window : int, default=4,
        Minimal length of the subsequences to compute words from.
    norm_options : array of bool, default=[False]
        If the array contains True, words are computed over mean-normed TS
        If the array contains False, words are computed over raw TS
        If both are set, words are computed for both.
        A value will be randomly chosen for each parameter-configuration.
    word_lengths : array of int, default=[7, 8]
        Length of the words to compute. A value will be randomly chosen for each
        parameter-configuration.
    use_first_differences : array of bool, default=[True, False],
        If the array contains True, words are computed over first order differences.
        If the array contains False, words are computed over the raw time series.
        If both are set, words are computed for both.
    feature_selection : str, default = "chi2_top_k"
        Sets the feature selections strategy to be used. Options from {"chi2_top_k",
        "none", "random"}. Large amounts of memory may be needed depending on the
        setting of bigrams (true is more) or alpha (larger is more).
        'chi2_top_k' reduces the number of words to at most 'max_feature_count',
        dropping values based on p-value.
        'random' reduces the number to at most 'max_feature_count', by randomly
        selecting features.
        'none' does not apply any feature selection and yields large bag of words
    max_feature_count : int, default=30_000
       size of the dictionary - number of words to use - if feature_selection set to
       "chi2" or "random". Else ignored.
    class_weight : {None, "balanced"}, dict or list of dicts, default=None
        From sklearn documentation:
        If None, all classes are assigned equal weights.
        The “balanced” mode uses the values of y to automatically adjust weights
        inversely proportional to class frequencies in the input data as
        n_samples / (n_classes * np.bincount(y))
        For multi-output, the weights of each column of y will be multiplied.
        A dictionary can also be provided to specify weights for each class manually.
        Note that these weights will be multiplied with sample_weight (passed through
        the fit method) if sample_weight is specified.
        Note: "balanced_subsample" is not supported as RidgeClassifierCV
        is not an ensemble model.
    random_state : int or None, default=None
        If `int`, random_state is the seed used by the random number generator;
        If `None`, the random number generator is the `RandomState` instance used
        by `np.random`.

    Attributes
    ----------
    n_classes_ : int
        The number of classes.
    classes_ : list
        The classes labels.

    See Also
    --------
    MUSE

    References
    ----------
    .. [1] Patrick Schäfer and Ulf Leser, "WEASEL 2.0 -- A Random Dilated Dictionary
    Transform for Fast, Accurate and Memory Constrained Time Series Classification",
    Preprint, https://arxiv.org/abs/2301.10194

    Examples
    --------
    >>> from aeon.classification.dictionary_based import WEASEL_V2
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> clf = WEASEL_V2()
    >>> clf.fit(X_train, y_train)
    WEASEL_V2(...)
    >>> y_pred = clf.predict(X_test)
    """

    _tags = {
        "capability:multithreading": True,
        "algorithm_type": "dictionary",
    }

    def __init__(
        self,
        min_window=4,
        norm_options=(False,),  # tuple
        word_lengths=(7, 8),
        use_first_differences=(True, False),
        feature_selection="chi2_top_k",
        max_feature_count=30_000,
        class_weight=None,
        n_jobs=1,
        random_state=None,
    ):
        self.norm_options = norm_options
        self.word_lengths = word_lengths
        self.min_window = min_window
        self.max_feature_count = max_feature_count
        self.use_first_differences = use_first_differences
        self.feature_selection = feature_selection
        self.clf = None

        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def _fit(self, X, y):
        """Build a WEASEL classifiers from the training set (X, y).

        Parameters
        ----------
        X : 3D np.ndarray
            The training data shape = (n_cases, n_channels, n_timepoints).
        y : 1D np.ndarray
            The class labels shape = (n_cases).

        Returns
        -------
        self :
            Reference to self.
        """
        self._n_jobs = check_n_jobs(self.n_jobs)

        self.transform = WEASELTransformerV2(
            min_window=self.min_window,
            norm_options=self.norm_options,
            word_lengths=self.word_lengths,
            use_first_differences=self.use_first_differences,
            feature_selection=self.feature_selection,
            max_feature_count=self.max_feature_count,
            random_state=self.random_state,
            n_jobs=self._n_jobs,
        )
        words = self.transform.fit_transform(X, y)

        # use RidgeClassifierCV for classification
        self.clf = RidgeClassifierCV(
            alphas=np.logspace(-1, 5, 10), class_weight=self.class_weight
        )
        self.clf.fit(words, y)

        if hasattr(self.clf, "best_score_"):
            self.cross_val_score = self.clf.best_score_

        return self

    def _predict(self, X) -> np.ndarray:
        """Predict class values of n instances in X.

        Parameters
        ----------
        X : 3D np.ndarray
            The data to make predictions for, shape = (n_cases, n_channels,
            n_timepoints).

        Returns
        -------
        1D np.ndarray
            Predicted class labels shape = (n_cases).
        """
        bag = self.transform.transform(X)
        return self.clf.predict(bag)

    def _predict_proba(self, X) -> np.ndarray:
        """Predicts labels probabilities for sequences in X.

        Parameters
        ----------
        X : 3D np.ndarray of shape = [n_cases, n_channels, n_timepoints]
            The data to make predict probabilities for.

        Returns
        -------
        y : array-like, shape = [n_cases, n_classes_]
            Predicted probabilities using the ordering in classes_.
        """
        m = getattr(self.clf, "predict_proba", None)
        if callable(m):
            bag = self.transform.transform(X)
            return self.clf.predict_proba(bag)
        else:
            return super()._predict_proba(X)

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
        dict
            Parameters to create testing instances of the class.
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        return {"feature_selection": "none"}


class WEASELTransformerV2:
    """The Word Extraction for Time Series Classifier v2.0 Transformation.

    WEASEL 2.0 has three key parameters that are automatically set based on the
    length of the time series:
    (1) Minimal window length: Typically defaulted to 4
    (2) Maximal window length: Typically chosen from
        24, 44 or 84 depending on the time series length.
    (3) Ensemble size: Typically chosen from 50, 100, 150, to derive
        a feature vector of roughly 20k up to 70k features (distinct words).

    From the other parameters passed, WEASEL chosen random values for each set
    of configurations. E.g. for each of 150 configurations, a random value is chosen
    from the below options.

    Parameters
    ----------
    min_window : int, default=4,
        Minimal length of the subsequences to compute words from.
    norm_options : array of bool, default=[False],
        If the array contains True, words are computed over mean-normed TS
        If the array contains False, words are computed over raw TS
        If both are set, words are computed for both.
        A value will be randomly chosen for each parameter-configuration.
    word_lengths : array of int, default=[7, 8],
        Length of the words to compute. A value will be randomly chosen for each
        parameter-configuration.
    use_first_differences: array of bool, default=[True, False],
        If the array contains True, words are computed over first order differences.
        If the array contains False, words are computed over the raw time series.
        If both are set, words are computed for both.
    feature_selection: {"chi2_top_k", "none", "random"}, default: chi2_top_k
        Sets the feature selections strategy to be used. Large amounts of memory may be
        needed depending on the setting of bigrams (true is more) or
        alpha (larger is more).
        'chi2_top_k' reduces the number of words to at most 'max_feature_count',
        dropping values based on p-value.
        'random' reduces the number to at most 'max_feature_count',
        by randomly selecting features.
        'none' does not apply any feature selection and yields large bag of words
    max_feature_count : int, default=30_000
       size of the dictionary - number of words to use - if feature_selection set to
       "chi2" or "random". Else ignored.
    random_state: int or None, default=None
        Seed for random, integer
    n_jobs : int, default=1
        Number of CPU cores to use.
    """

    def __init__(
        self,
        min_window=4,
        norm_options=(False,),  # tuple
        word_lengths=(7, 8),
        use_first_differences=(True, False),
        feature_selection="chi2_top_k",
        max_feature_count=30_000,
        random_state=None,
        n_jobs=1,
    ):
        self.min_window = min_window
        self.norm_options = norm_options
        self.word_lengths = word_lengths
        self.use_first_differences = use_first_differences
        self.feature_selection = feature_selection
        self.max_feature_count = max_feature_count
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.alphabet_sizes = [2]
        self.binning_strategies = ["equi-depth", "equi-width"]

        self.anova = False
        self.variance = True
        self.bigrams = False
        self.lower_bounding = True
        self.remove_repeat_words = False

        self.max_window = MAX_WINDOW_LARGE
        self.ensemble_size = ENSEMBLE_SIZE_LARGE
        self.window_sizes = []
        self.n_timepoints_ = 0
        self.n_cases_ = 0

        self.SFA_transformers = []
        # Set at fit time only for feature_selection == "chi2_top_k" (see
        # _GroupedWeaselEnsemble); SFA_transformers is left empty then.
        self._grouped_ensemble = None

    def fit_transform(self, X, y=None):
        """Build a WEASEL model from the training set (X, y).

        Parameters
        ----------
        X : 3D np.ndarray of shape = [n_cases, n_channels, n_timepoints]
            The training data.
        y : array-like, shape = [n_cases]
            The class labels.

        Returns
        -------
        scipy csr_matrix, transformed features
        """
        # Window length parameter space dependent on series length
        self.n_cases_, self.n_timepoints_ = X.shape[0], X.shape[-1]

        XX = X.squeeze(1)

        # avoid overfitting with too many features
        if self.n_cases_ < SWITCH_SMALL_INSTANCES:
            self.max_window = MAX_WINDOW_SMALL
            self.ensemble_size = ENSEMBLE_SIZE_SMALL
        elif self.n_timepoints_ < SWITCH_MEDIUM_LENGTH:
            self.max_window = MAX_WINDOW_MEDIUM
            self.ensemble_size = ENSEMBLE_SIZE_MEDIUM
        else:
            self.max_window = MAX_WINDOW_LARGE
            self.ensemble_size = ENSEMBLE_SIZE_LARGE

        self.max_window = int(min(self.n_timepoints_, self.max_window))
        if self.min_window > self.max_window:
            raise ValueError(
                f"Error in WEASEL, min_window ="
                f"{self.min_window} is bigger"
                f" than max_window ={self.max_window},"
                f" series length is {self.n_timepoints_}"
                f" try set min_window to be smaller than series length in "
                f"the constructor, but the classifier may not work at "
                f"all with very short series"
            )

        if (self.feature_selection == "chi2_top_k") and (y is None):
            raise ValueError(
                "Class values must be provided for chi2_top_k feature selection."
            )

        # Randomly choose window sizes
        self.window_sizes = np.arange(self.min_window, self.max_window + 1, 1)

        if self.feature_selection == "chi2_top_k":
            # See _GroupedWeaselEnsemble: shares work across ensemble
            # members whose random draws collide, same output otherwise.
            self._grouped_ensemble = _GroupedWeaselEnsemble(
                ensemble_size=self.ensemble_size,
                window_sizes=self.window_sizes,
                norm_options=self.norm_options,
                word_lengths=self.word_lengths,
                binning_strategies=self.binning_strategies,
                use_first_differences=self.use_first_differences,
                max_feature_count=self.max_feature_count,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
            all_words = self._grouped_ensemble.fit_transform(XX, y)
            self.total_features_count = all_words.shape[1]
            return all_words.astype(np.float32, copy=False)

        parallel_res = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_parallel_fit)(
                i,
                XX,
                safe_copy(y),
                self.window_sizes,
                self.alphabet_sizes,
                self.word_lengths,
                self.n_timepoints_,
                self.norm_options,
                self.use_first_differences,
                self.binning_strategies,
                self.variance,
                self.anova,
                self.bigrams,
                self.lower_bounding,
                self.n_jobs,
                self.max_feature_count,
                self.ensemble_size,
                self.feature_selection,
                self.remove_repeat_words,
                self.random_state,
            )
            for i in range(self.ensemble_size)
        )

        sfa_words = []
        for words, transformer in parallel_res:
            self.SFA_transformers.extend(transformer)
            sfa_words.extend(words)

        # merging arrays from different threads
        if type(sfa_words[0]) is np.ndarray:
            all_words = np.concatenate(sfa_words, axis=1)
        else:
            all_words = hstack(sfa_words)
        self.total_features_count = all_words.shape[1]

        return all_words.astype(np.float32, copy=False)

    def transform(self, X, y=None):
        """Transform X into a WEASEL model.

        Parameters
        ----------
        X : 3D np.ndarray of shape = [n_cases, n_channels, n_timepoints]
           The data to make predictions for.
        y : ignored argument for interface compatibility

        Returns
        -------
        scipy csr_matrix, transformed features
        """
        return self._transform_words(X)

    def _transform_words(self, X):
        XX = X.squeeze(1)

        if self._grouped_ensemble is not None:
            all_words = self._grouped_ensemble.transform(XX)
            return all_words.astype(np.float32, copy=False)

        parallel_res = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(transformer.transform)(XX) for transformer in self.SFA_transformers
        )

        all_words = list(parallel_res)
        all_words = (
            np.concatenate(all_words, axis=1)
            if type(all_words[0]) is np.ndarray
            else hstack(all_words)
        )
        return all_words.astype(np.float32, copy=False)


def _parallel_fit(
    i,
    X,
    y,
    window_sizes,
    alphabet_sizes,
    word_lengths,
    n_timepoints,
    norm_options,
    use_first_differences,
    binning_strategies,
    variance,
    anova,
    bigrams,
    lower_bounding,
    n_jobs,
    max_feature_count,
    ensemble_size,
    feature_selection,
    remove_repeat_words,
    random_state,
):
    if random_state is None:
        rng = check_random_state(None)
    else:
        rng = check_random_state(random_state + i)

    window_size = rng.choice(window_sizes)
    dilation = np.maximum(
        1,
        np.int32(2 ** rng.uniform(0, np.log2((n_timepoints - 1) / (window_size - 1)))),
    )

    alphabet_size = rng.choice(alphabet_sizes)

    # maximize word-length
    word_length = min(window_size - 2, rng.choice(word_lengths))
    norm = rng.choice(norm_options)
    binning_strategy = rng.choice(binning_strategies)

    all_transformers = []
    all_words = []
    for first_difference in use_first_differences:
        transformer = SFAFast(
            variance=variance,
            word_length=word_length,
            alphabet_size=alphabet_size,
            window_size=window_size,
            norm=norm,
            anova=anova,
            binning_method=binning_strategy,
            remove_repeat_words=remove_repeat_words,
            bigrams=bigrams,
            dilation=dilation,
            lower_bounding=lower_bounding,
            first_difference=first_difference,
            feature_selection=feature_selection,
            max_feature_count=max_feature_count // ensemble_size,
            random_state=i,
            return_sparse=False,
            n_jobs=n_jobs,
        )

        # generate SFA words on sample
        words = transformer.fit_transform(X, y)
        all_words.append(words)
        all_transformers.append(transformer)
    return all_words, all_transformers


@staticmethod
def safe_copy(y):
    return y.copy() if y is not None else y
