"""Test for SFA transformer."""

import sys

import numpy as np
import pytest

from aeon.datasets import load_unit_test
from aeon.transformations.collection.dictionary_based import SFA, SFAFast, SFAWhole
from aeon.transformations.collection.dictionary_based._sfa_fast import (
    _binning_dft,
    _fast_fourier_transform,
    _mft,
)


@pytest.mark.parametrize(
    "binning_method", ["equi-depth", "equi-width", "information-gain", "kmeans"]
)
def test_transformer(binning_method):
    """Check the transformer has changed the data correctly."""
    # load training data
    X = np.random.rand(10, 1, 150)
    y = np.random.randint(0, 2, 10)

    word_length = 6
    alphabet_size = 4

    p = SFA(
        word_length=word_length,
        alphabet_size=alphabet_size,
        binning_method=binning_method,
    )
    p.fit(X, y)

    assert p.breakpoints.shape == (word_length, alphabet_size)
    i = sys.float_info.max if binning_method == "information-gain" else 0
    assert np.equal(i, p.breakpoints[1, :-1]).all()  # imag component is 0 or inf
    _ = p.transform(X, y)


@pytest.mark.parametrize("use_fallback_dft", [True, False])
@pytest.mark.parametrize("norm", [True, False])
def test_dft_mft(use_fallback_dft, norm):
    """Test the DFT and MFT of the SFA transformer."""
    # load training data
    X = np.random.rand(10, 1, 150)
    y = np.random.randint(0, 2, 10)
    X_tab = X.squeeze()

    word_length = 6
    alphabet_size = 4

    # Single DFT transformation
    window_size = X_tab.shape[1]

    p = SFA(
        word_length=6,
        alphabet_size=4,
        window_size=window_size,
        norm=norm,
        use_fallback_dft=use_fallback_dft,
    ).fit(X, y)

    if use_fallback_dft:
        dft = p._discrete_fourier_transform(X_tab[0], word_length, norm, 1, True)
    else:
        dft = p._fast_fourier_transform(X_tab[0])

    mft = p._mft(X_tab[0])

    assert (mft - dft < 0.0001).all()

    # Windowed DFT transformation
    window_size = 140

    p = SFA(
        word_length=word_length,
        alphabet_size=alphabet_size,
        window_size=window_size,
        norm=norm,
        use_fallback_dft=use_fallback_dft,
    ).fit(X, y)

    mft = p._mft(X_tab[0])
    for i in range(len(X_tab[0]) - window_size + 1):
        if use_fallback_dft:
            dft = p._discrete_fourier_transform(
                X_tab[0, i : window_size + i], word_length, norm, 1, True
            )
        else:
            dft = p._fast_fourier_transform(X_tab[0, i : window_size + i])

        assert (mft[i] - dft < 0.001).all()

    assert len(mft) == len(X_tab[0]) - window_size + 1
    assert len(mft[0]) == word_length


test_dft_mft(True, True)


def test_fallback_dft_constant_windows_with_rounding_std():
    """Test fallback DFT treats constant windows as constant, like the FFT path.

    The mean of a constant window is often not exactly its value, so its std is
    about 1e-17 rather than 0. Dividing by that std turned near-zero
    coefficients into values of order one.
    """
    window_size = 10
    inverse_sqrt = 1 / np.sqrt(window_size)
    for value in np.random.default_rng(0).uniform(-10, 10, 50):
        dft = SFA._discrete_fourier_transform(
            np.full(window_size, value), 8, True, inverse_sqrt, True
        )
        assert np.abs(dft).max() < 1e-10


@pytest.mark.parametrize("norm", [True, False])
def test_nyquist_imaginary_coefficient_is_exactly_zero(norm):
    """Test the imaginary part of the Nyquist coefficient is exactly 0.

    When word_length reaches window_size, the DFT includes the Nyquist frequency,
    where sin(pi * n) is exactly 0. math.sin returns rounding noise of about 1e-16
    instead, and the sign of that noise decided the SFA letter, so the words could
    change between numba JIT on and off.
    """
    window_size = 10
    word_length = 10 if norm else 12
    nyquist_imag = 9 if norm else 11
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 1, 40))
    y = np.array([0, 1] * 3)

    sfa = SFA(
        word_length=word_length,
        window_size=window_size,
        norm=norm,
        alphabet_size=4,
        lower_bounding=False,
        bigrams=False,
    ).fit(X, y)
    assert sfa._use_fallback_dft

    for series in X[:, 0]:
        dft = SFA._discrete_fourier_transform(
            series[:window_size],
            word_length,
            norm,
            sfa.inverse_sqrt_win_size,
            False,
        )
        assert dft[nyquist_imag] == 0
        assert (sfa._mft(series)[:, nyquist_imag] == 0).all()

    assert SFA._get_phis(window_size, 12)[11] == 0


@pytest.mark.parametrize("binning_method", ["equi-depth", "information-gain"])
def test_sfa_anova(binning_method):
    """Test the SFA transformer with ANOVA one-sided test."""
    # load training data
    X = np.random.rand(10, 1, 150)
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    word_length = 6
    alphabet_size = 4

    # SFA with ANOVA one-sided test
    window_size = 32
    p = SFA(
        word_length=word_length,
        anova=True,
        alphabet_size=alphabet_size,
        window_size=window_size,
        binning_method=binning_method,
    ).fit(X, y)

    assert p.breakpoints.shape == (word_length, alphabet_size)
    _ = p.transform(X, y)

    # SFA with first feq coefficients
    p2 = SFA(
        word_length=word_length,
        anova=False,
        alphabet_size=alphabet_size,
        window_size=window_size,
        binning_method=binning_method,
    ).fit(X, y)

    assert p.dft_length != p2.dft_length
    assert (p.breakpoints != p2.breakpoints).any()
    _ = p2.transform(X, y)


#
@pytest.mark.parametrize("word_length", [6, 7])
@pytest.mark.parametrize("alphabet_size", [4, 5])
@pytest.mark.parametrize("window_size", [5, 6])
@pytest.mark.parametrize("bigrams", [True, False])
@pytest.mark.parametrize("levels", [1, 2])
@pytest.mark.parametrize("use_fallback_dft", [True, False])
def test_word_lengths(
    word_length, alphabet_size, window_size, bigrams, levels, use_fallback_dft
):
    """Test word lengths larger than the window-length.

    Params:
    - word_length (int): The length of the words.
    - alphabet_size (int): The size of the alphabet.
    - window_size (int): The size of the sliding window.
    - bigrams (bool): Whether to use bigrams.
    - levels (int): The number of levels for multi-resolution SFA.
    - use_fallback_dft (bool): Whether to use the fallback DFT implementation.
    """
    # training data
    X = np.random.rand(10, 1, 150)
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    p = SFA(
        word_length=word_length,
        alphabet_size=alphabet_size,
        window_size=window_size,
        bigrams=bigrams,
        levels=levels,
        use_fallback_dft=use_fallback_dft,
    ).fit(X, y)

    assert p.breakpoints is not None
    _ = p.transform(X, y)


def test_bit_size():
    """Test the bit size of transformed data by the SFA transformer."""
    # load training data
    X = np.random.rand(10, 1, 150)
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    word_length = 40
    alphabet_size = 12
    window_size = 75

    p = SFA(
        word_length=word_length,
        alphabet_size=alphabet_size,
        levels=2,
        bigrams=True,
        window_size=window_size,
    ).fit(X, y)

    w = p.transform(X)
    lengths = [x.bit_length() for x in list(w[0][0].keys())]

    assert np.min(lengths) > 128
    assert len(p.word_list(list(w[0][0].keys())[0])[0]) == 40


def test_typed_dict():
    """Test typed dictionaries."""
    # load training data
    X = np.random.rand(10, 1, 150)
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    word_length = 6
    alphabet_size = 4

    p = SFA(
        word_length=word_length,
        alphabet_size=alphabet_size,
        levels=2,
        typed_dict=True,
    )
    p.fit(X, y)
    word_list = p.bag_to_string(p.transform(X, y)[0][0])

    word_length = 6
    alphabet_size = 4

    p2 = SFA(
        word_length=word_length,
        alphabet_size=alphabet_size,
        levels=2,
        typed_dict=False,
    )
    p2.fit(X, y)
    word_list2 = p2.bag_to_string(p2.transform(X, y)[0][0])

    assert word_list == word_list2


def test_sfa_fast_transform_after_fit():
    """Test transform called after fit returns the same result as fit_transform()."""
    X_train, y_train = load_unit_test(split="train")

    # Fit, then transform
    sfa = SFAFast()
    sfa.fit(X_train, y_train)
    x = sfa.transform(X_train, y_train)

    # Fit_transform, then transform
    sfa = SFAFast()
    sfa.fit_transform(X_train, y_train)
    y = sfa.transform(X_train, y_train)

    # Assert that the two csr_matrix are equal
    assert (
        x.shape == y.shape
        and x.dtype == y.dtype
        and np.all(x.indices == y.indices)
        and np.all(x.indptr == y.indptr)
        and np.allclose(x.data, y.data)
    )


@pytest.mark.parametrize(
    "alphabet_allocation_method", ["linear_scale", "log_scale", "sqrt_scale"]
)
def test_sfa_dynamic(alphabet_allocation_method):
    """Test the SFA transformer with dynamic alphabet-allocation methods."""
    X, y = load_unit_test(split="train")

    word_length = 8
    alphabet_size = 8
    window_size = 16

    # SFA with dynamic-alphabet-allocation
    p = SFAFast(
        word_length=word_length,
        alphabet_size=alphabet_size,
        window_size=window_size,
        binning_method="equi-width",
        alphabet_allocation_method=alphabet_allocation_method,
        feature_selection_strategy="pca",
    ).fit(X, y)

    # Check if the budget is correctly allocated
    assert np.mean(np.log2(p.alphabet_sizes)) <= np.log2(alphabet_size)

    # SFAWhole with dynamic-alphabet-allocation
    p = SFAWhole(
        word_length=word_length,
        alphabet_size=alphabet_size,
        binning_method="equi-width",
        alphabet_allocation_method=alphabet_allocation_method,
        feature_selection_strategy="pca",
    ).fit(X, y)

    # Check if the budget is correctly allocated
    assert np.mean(np.log2(p.alphabet_sizes)) <= np.log2(alphabet_size)


@pytest.mark.parametrize("window_size", [8, 20, 50])
@pytest.mark.parametrize("norm", [True, False])
def test_binning_dft_matches_per_case_fft(window_size, norm):
    """Test that _binning_dft matches one FFT call per case."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((15, 50))
    n_timepoints = X.shape[1]
    dft_length = window_size - (2 if norm else 0)
    dft_length += dft_length % 2

    result = _binning_dft(X, window_size, n_timepoints, dft_length, norm, 1.0, True)

    n_windows = int(np.ceil(n_timepoints / window_size))
    if n_windows > 1:
        expected = []
        for x in X:
            windows = [
                x[window_size * j : window_size * (j + 1)] for j in range(n_windows - 1)
            ]
            windows.append(x[n_timepoints - window_size :])
            expected.append(
                _fast_fourier_transform(np.array(windows), norm, dft_length, 1.0, True)
            )
        expected = np.concatenate(expected)
    else:
        expected = _fast_fourier_transform(X, norm, dft_length, 1.0, False)
    expected[:, 1::2] *= -1

    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("window_size", [6, 20, 50])
@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("lower_bounding", [True, False])
def test_mft_support_matches_all_coefficients(window_size, norm, lower_bounding):
    """Test the MFT of selected coefficients against the MFT of all coefficients."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((10, 50))
    n_coefs = window_size - (2 if norm else 0)
    support = np.sort(rng.choice(n_coefs, size=4, replace=False))
    dft_length = int(support.max()) + 1
    dft_length += dft_length % 2
    inverse_sqrt_win_size = 1.0 / np.sqrt(window_size)

    selected = _mft(
        X,
        window_size,
        dft_length,
        norm,
        support,
        False,
        True,
        inverse_sqrt_win_size,
        lower_bounding,
    )
    all_coefs = _mft(
        X,
        window_size,
        dft_length,
        norm,
        support,
        False,
        False,
        inverse_sqrt_win_size,
        lower_bounding,
    )

    assert selected.shape == (X.shape[0], X.shape[1] - window_size + 1, len(support))
    np.testing.assert_allclose(selected, all_coefs[:, :, support], rtol=1e-10)
