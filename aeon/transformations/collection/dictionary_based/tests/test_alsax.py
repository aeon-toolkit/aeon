"""Tests for the ALSAX transformation."""

import numpy as np
import pytest

from aeon.transformations.collection.dictionary_based import ALSAX


@pytest.mark.parametrize(
    "shape,n_segments,alphabet_size",
    [
        ((5, 1, 32), 4, 3),
        ((5, 1, 40), 8, 4),
        ((3, 2, 48), 6, 5),
        ((2, 4, 64), 8, 6),
    ],
)
def test_alsax_output_shapes_and_breakpoints(shape, n_segments, alphabet_size):
    """Test ALSAX output shapes, dtype, and breakpoint dimensions."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=shape)

    alsax = ALSAX(n_segments=n_segments, alphabet_size=alphabet_size, n_jobs=2)
    X_alsax = alsax.fit_transform(X)

    assert X_alsax.shape == (shape[0], shape[1], n_segments)
    assert X_alsax.dtype == np.dtype(np.intp)
    assert len(alsax.breakpoints_) == alphabet_size - 1
    assert len(alsax.breakpoints_mid_) == alphabet_size
    assert X_alsax.min() >= 0
    assert X_alsax.max() < alphabet_size


def test_alsax_known_symbols():
    """Test ALSAX produces expected symbols on a hand-crafted series."""
    X = np.array([[[-1.0, -1.0, -0.2, -0.2, 0.2, 0.2, 1.0, 1.0]]], dtype=np.float64)
    alphabet = np.array(["a", "b", "c", "d"])

    alsax = ALSAX(n_segments=4, alphabet_size=4, alphabet=alphabet, znormalize=False)
    X_alsax = alsax.fit_transform(X)

    expected = np.array([[["a", "b", "c", "d"]]])
    np.testing.assert_array_equal(X_alsax, expected)


def test_alsax_invalid_alphabet_size():
    """Test that non-positive alphabet_size raises a ValueError."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(4, 1, 16))
    with pytest.raises(ValueError, match="alphabet_size"):
        ALSAX(alphabet_size=0).fit(X)
