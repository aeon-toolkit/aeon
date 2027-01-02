"""WEASEL test code."""

import numpy as np
import pytest
from sklearn.feature_selection import chi2
from sklearn.linear_model import RidgeClassifierCV

from aeon.classification.dictionary_based._weasel import WEASEL
from aeon.classification.dictionary_based._weasel_v2 import (
    WEASEL_V2,
    WEASELTransformerV2,
    _bag_of_words,
    _breakpoints,
    _chi2_class_stats,
    _chi2_pvalues,
    _feature_name_set,
    _sorted_rounded_columns,
)
from aeon.datasets import load_unit_test
from aeon.transformations.collection.dictionary_based._sfa_fast import (
    create_bag_feature_selection,
    create_bag_transform,
    create_dict,
    create_feature_names,
    mcb,
)


def test_weasel_score():
    """Test of WEASEL train estimate on unit test data."""
    # load unit test data
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")

    # train weasel
    weasel = WEASEL(random_state=0)
    weasel.fit(X_train, y_train)
    score = weasel.score(X_test, y_test)

    assert isinstance(score, float)
    np.testing.assert_almost_equal(score, 0.727272, decimal=4)


def test_weasel_v2_score():
    """Test of WEASEL v2 train estimate on unit test data."""
    # load unit test data
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")

    # train weasel
    weasel = WEASEL_V2(random_state=0)
    weasel.fit(X_train, y_train)
    score = weasel.score(X_test, y_test)

    assert isinstance(score, float)
    np.testing.assert_almost_equal(score, 0.90909, decimal=4)


def test_weasel_v2_transform_no_y_unsupervised():
    """Test of WEASELTransformerV2 without y."""
    # load unit test data
    X_train, y_train = load_unit_test(split="train")

    # train weasel
    weasel = WEASELTransformerV2(random_state=0, feature_selection="none")
    all_words = weasel.fit_transform(X_train)

    np.testing.assert_equal(len(all_words), X_train.shape[0])


def test_weasel_v2_transform_float_output():
    """Test WEASELTransformerV2 output is a float dtype.

    Some versions of sklearn RidgeClassifierCV incorrectly convert values
    using the input dtype, which can cause issues.
    """
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")

    weasel = WEASELTransformerV2(random_state=0)
    Xt_train = weasel.fit_transform(X_train, y_train)
    Xt_test = weasel.transform(X_test)

    assert Xt_train.dtype == np.float32
    assert Xt_test.dtype == np.float32

    clf = RidgeClassifierCV(alphas=np.logspace(-1, 5, 10)).fit(Xt_train, y_train)
    assert not np.allclose(clf.coef_, 0)
    np.testing.assert_almost_equal(clf.score(Xt_test, y_test), 0.90909, decimal=4)


def test_weasel_v2_transform_no_y_supervised():
    """Test of WEASELTransformerV2 without y."""
    # load unit test data
    X_train, y_train = load_unit_test(split="train")

    # train weasel
    weasel = WEASELTransformerV2(random_state=0, feature_selection="chi2_top_k")

    with pytest.raises(
        ValueError,
        match="Class values must be provided for chi2_top_k feature selection.",
    ):
        weasel.fit_transform(X_train)  # Should fail here


def test_weasel_v2_grouped_ensemble_dispatch():
    """Test that the ensemble-sharing fast path is used only when expected.

    WEASELTransformerV2 should only use the ensemble-sharing fast path
    (`_GroupedWeaselEnsemble`) for feature_selection="chi2_top_k", and leave
    other feature_selection settings on the original per-member path.
    """
    X_train, y_train = load_unit_test(split="train")

    weasel_chi2 = WEASELTransformerV2(random_state=0, feature_selection="chi2_top_k")
    weasel_chi2.fit_transform(X_train, y_train)
    assert weasel_chi2._grouped_ensemble is not None

    weasel_none = WEASELTransformerV2(random_state=0, feature_selection="none")
    weasel_none.fit_transform(X_train, y_train)
    assert weasel_none._grouped_ensemble is None


@pytest.mark.parametrize("max_word", [2**8, 2**30])
def test_weasel_v2_feature_names_and_bag_of_words(max_word):
    """Test the word helpers of WEASEL 2.0 against the SFAFast functions."""
    rng = np.random.default_rng(0)
    words = rng.integers(0, max_word, size=(30, 40)).astype(np.uint32)
    words[:, :20] = words[0, :20]  # repeated words
    X_index = np.arange(words.shape[1])

    feature_names = np.array(list(create_feature_names(words)))
    if max_word < 2**24:
        assert list(_feature_name_set(words)) == list(feature_names)

    idx = np.arange(len(feature_names), dtype=np.uint32)
    expected, _ = create_bag_feature_selection(
        X_index, words.shape[0], idx, feature_names, words, False
    )
    bag = _bag_of_words(words, feature_names, X_index, fit=True)
    np.testing.assert_array_equal(bag, expected)

    selected = feature_names[rng.permutation(len(feature_names))[:25]]
    idx = np.arange(len(selected), dtype=np.uint32)
    expected, _ = create_bag_transform(
        X_index, len(selected), "chi2_top_k", create_dict(selected, idx), words, False
    )
    bag = _bag_of_words(words, selected, X_index, fit=False)
    np.testing.assert_array_equal(bag, expected)


@pytest.mark.parametrize("n_classes", [2, 4])
def test_weasel_v2_chi2_pvalues(n_classes):
    """Test that _chi2_pvalues gives exactly the p-values of sklearn's chi2."""
    rng = np.random.default_rng(1)
    bag = rng.poisson(1.0, size=(50, 300)).astype(np.uint32)
    bag[:, :10] = 0  # features that never occur
    y = rng.integers(0, n_classes, size=50).astype(str)

    _, expected = chi2(bag, y)
    p = _chi2_pvalues(bag, _chi2_class_stats(y))
    np.testing.assert_array_equal(p, expected)


@pytest.mark.parametrize("binning_method", ["equi-depth", "equi-width"])
def test_weasel_v2_breakpoints(binning_method):
    """Test that _breakpoints gives exactly the breakpoints of mcb."""
    rng = np.random.default_rng(2)
    for n_rows in [1, 2, 7, 100]:
        dft = rng.standard_normal((n_rows, 8))
        alphabet_sizes = np.full(8, 2, dtype=np.int64)
        expected = mcb(dft, alphabet_sizes, 8, binning_method)
        columns = _sorted_rounded_columns(dft)
        breakpoints = _breakpoints(columns, binning_method == "equi-depth")
        np.testing.assert_array_equal(breakpoints, expected)
