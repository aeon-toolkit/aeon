"""Tests for BORF."""

import numpy as np
import pytest

from aeon.transformations.collection.dictionary_based._borf import _sax


@pytest.mark.parametrize(
    "series",
    [np.full(100, 1000.1), np.array([0.0, 1e-200, 0.0, 1e-200])],
)
def test_sax_zero_words_for_constant_or_underflowing_series(series):
    """Constant series and underflowing variance produce all-zero SAX words."""
    window_size, word_length = 4, 2
    words = _sax(series, window_size, word_length, bins=np.array([-0.5, 0.5]))
    expected = np.zeros((len(series) - window_size + 1, word_length), dtype=np.uint16)
    np.testing.assert_array_equal(words, expected, strict=True)


def test_sax_non_constant_series():
    """Rising and falling steps give opposite SAX words."""
    series = np.array([1.0, 1.0, 3.0, 3.0, 1.0, 1.0])
    words = _sax(series, window_size=4, word_length=2, bins=np.array([-0.5, 0.5]))
    np.testing.assert_array_equal(words, [[0, 2], [1, 1], [2, 0]])
