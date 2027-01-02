"""Test Hidalgo segmenter."""

import warnings

import numpy as np
import pytest

from aeon.segmentation._hidalgo import HidalgoSegmenter, _binom, _partition_function


def test_hidalgo_empty_sampling_raises_valueerror():
    """Test that empty sampling after filtering raises informative error."""
    X = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0], [4.0, 5.0, 6.0]])
    seg = HidalgoSegmenter(K=2, q=2, n_iter=10, burn_in=0.9, sampling_rate=10, seed=1)
    with pytest.raises(ValueError, match="No valid samples"):
        seg.fit(X)


def test_hidalgo_valid_configuration():
    """Test that valid configuration produces valid results."""
    X = np.random.default_rng(42).standard_normal((50, 4))
    seg = HidalgoSegmenter(K=2, q=2, n_iter=50, burn_in=0.3, sampling_rate=2, seed=42)
    result = seg.fit_predict(X, axis=0)
    assert result is not None
    assert len(result) == 50
    assert np.all((result >= -1) & (result < 2))


def test_hidalgo_boundary_sampling():
    """Test boundary conditions for sampling parameters."""
    X = np.random.default_rng(42).standard_normal((30, 3))
    seg = HidalgoSegmenter(K=2, q=2, n_iter=100, burn_in=0.5, sampling_rate=5, seed=42)
    result = seg.fit_predict(X, axis=0)
    assert result is not None
    assert len(result) == 30


def test_partition_function():
    """Test Hidalgo segmenter partition function."""
    p = _partition_function(10, 2, 0, 1)
    assert p == 8.0
    b = _binom(10, 2)
    assert b == 45.0


def test_hidalgo_zero_distance_duplicate_rows():
    """Test that Hidalgo handles duplicate rows without numerical errors."""
    X = np.array(
        [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]
    )
    seg = HidalgoSegmenter(
        K=2,
        q=2,
        n_iter=50,
        burn_in=0.2,
        sampling_rate=5,
        seed=1,
    )
    out = seg.fit_predict(X, axis=0)
    assert out is not None
    assert isinstance(out, np.ndarray)
    assert len(out) == len(X)


@pytest.mark.parametrize("groups", [2, 3])
def test_hidalgo_empty_components_no_divide_by_zero(groups):
    """Test that empty components sample mixture weights without divide-by-zero."""
    X = np.random.default_rng(42).normal(size=(12, 3))
    seg = HidalgoSegmenter(
        K=groups,
        fixed_Z=True,
        n_iter=12,
        seed=1,
        burn_in=0.5,
        sampling_rate=2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(divide="raise", invalid="raise"):
            seg.fit(X, axis=0)
    assert seg._p.shape == (groups,)
    assert np.isfinite(seg._p).all()
    assert (seg._p >= 0).all()
    np.testing.assert_allclose(seg._p.sum(), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(seg._Z, np.zeros(len(X), dtype=int))


def test_hidalgo_free_assignments_empty_component_no_warning():
    """Test free-assignment sampling avoids divide-by-zero when a component empties."""
    X = np.random.default_rng(42).normal(size=(12, 3))
    for seed in range(5):
        seg = HidalgoSegmenter(
            K=3,
            fixed_Z=False,
            n_iter=12,
            seed=seed,
            burn_in=0.5,
            sampling_rate=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with np.errstate(divide="raise", invalid="raise"):
                seg.fit(X, axis=0)
        assert seg._p.shape == (3,)
        assert np.isfinite(seg._p).all()
        assert (seg._p >= 0).all()
        np.testing.assert_allclose(seg._p.sum(), 1.0, atol=1e-12, rtol=0)
