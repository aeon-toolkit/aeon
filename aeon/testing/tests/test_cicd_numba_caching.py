"""Tests for CI/CD numba caching invalidation logic."""

import pickle

import numba
import pytest

from aeon.testing import _cicd_numba_caching as caching


class _DummyIndexCache:
    """Minimal stand-in for numba.core.caching.IndexDataCacheFile."""

    def __init__(self, index_path, source_stamp, version=numba.__version__):
        self._index_path = str(index_path)
        self._source_stamp = source_stamp
        self._version = version

    def save(self, overloads):
        data = pickle.dumps((self._source_stamp, overloads))
        with open(self._index_path, "wb") as f:
            pickle.dump(self._version, f, protocol=-1)
            f.write(data)


def test_same_size_content_change_invalidates_cache(tmp_path, monkeypatch):
    """Modifying a file without changing its byte size must invalidate the cache."""
    monkeypatch.setattr(caching, "CHANGED_FILES", set())

    src = tmp_path / "mod.py"
    src.write_text("x = a + b\n", encoding="utf-8")
    size_v1 = src.stat().st_size
    index_path = tmp_path / "mod.nbi"

    stamp_v1 = (
        caching._hash_file_contents(src),
        caching._normalize_relpath(src, root=tmp_path),
    )
    cache_v1 = _DummyIndexCache(index_path, stamp_v1)
    cache_v1.save({"sig": "compiled_v1"})

    # Same byte length ("+" -> "-"), different content
    src.write_text("x = a - b\n", encoding="utf-8")
    assert src.stat().st_size == size_v1

    stamp_v2 = (
        caching._hash_file_contents(src),
        caching._normalize_relpath(src, root=tmp_path),
    )
    cache_v2 = _DummyIndexCache(index_path, stamp_v2)

    assert caching.custom_load_index(cache_v2) == {}


def test_unchanged_content_hits_cache(tmp_path, monkeypatch):
    """Identical file contents should return cached overloads."""
    monkeypatch.setattr(caching, "CHANGED_FILES", set())

    src = tmp_path / "mod.py"
    src.write_text("x = a + b\n", encoding="utf-8")
    index_path = tmp_path / "mod.nbi"

    stamp = (
        caching._hash_file_contents(src),
        caching._normalize_relpath(src, root=tmp_path),
    )
    cache = _DummyIndexCache(index_path, stamp)
    cache.save({"sig": "compiled_v1"})

    assert caching.custom_load_index(cache) == {"sig": "compiled_v1"}


def test_changed_files_matches_relative_path_not_basename(tmp_path, monkeypatch):
    """Changing pkg_a/utils.py must not invalidate pkg_b/utils.py."""
    pkg_a = tmp_path / "pkg_a"
    pkg_b = tmp_path / "pkg_b"
    pkg_a.mkdir()
    pkg_b.mkdir()

    file_a = pkg_a / "utils.py"
    file_b = pkg_b / "utils.py"
    file_a.write_text("x = 1\n", encoding="utf-8")
    file_b.write_text("x = 2\n", encoding="utf-8")

    stamp_a = (
        caching._hash_file_contents(file_a),
        caching._normalize_relpath(file_a, root=tmp_path),
    )
    stamp_b = (
        caching._hash_file_contents(file_b),
        caching._normalize_relpath(file_b, root=tmp_path),
    )

    cache_a = _DummyIndexCache(tmp_path / "a.nbi", stamp_a)
    cache_b = _DummyIndexCache(tmp_path / "b.nbi", stamp_b)
    cache_a.save({"sig": "a"})
    cache_b.save({"sig": "b"})

    monkeypatch.setattr(caching, "CHANGED_FILES", {"pkg_a/utils.py"})

    assert caching.custom_load_index(cache_a) == {}
    assert caching.custom_load_index(cache_b) == {"sig": "b"}


@pytest.mark.parametrize("bad_version", ["0.0.0", "999.0.0"])
def test_version_mismatch_invalidates_cache(tmp_path, monkeypatch, bad_version):
    """A different Numba version must invalidate the cache."""
    monkeypatch.setattr(caching, "CHANGED_FILES", set())

    src = tmp_path / "mod.py"
    src.write_text("x = 1\n", encoding="utf-8")
    index_path = tmp_path / "mod.nbi"

    stamp = (
        caching._hash_file_contents(src),
        caching._normalize_relpath(src, root=tmp_path),
    )
    _DummyIndexCache(index_path, stamp, version=bad_version).save({"sig": "old"})
    cache_new = _DummyIndexCache(index_path, stamp, version=numba.__version__)

    assert caching.custom_load_index(cache_new) == {}


def test_missing_index_returns_empty_dict(tmp_path, monkeypatch):
    """Missing index file should return an empty dict."""
    monkeypatch.setattr(caching, "CHANGED_FILES", set())
    cache = _DummyIndexCache(tmp_path / "missing.nbi", (b"abc", "aeon/mod.py"))
    assert caching.custom_load_index(cache) == {}
