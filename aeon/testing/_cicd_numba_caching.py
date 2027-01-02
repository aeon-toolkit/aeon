"""Custom logic for numba caching during the cicd run."""

import hashlib
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numba.core.caching
import numba.core.decorators

_REPO_ROOT = Path(__file__).resolve().parents[2]
CHANGED_FILES: set[str] = set()


def _hash_file_contents(path: str | os.PathLike) -> bytes:
    """Return the SHA-256 digest of a file's contents."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).digest()


def _normalize_relpath(
    path: str | os.PathLike, root: str | os.PathLike = _REPO_ROOT
) -> str:
    """Return a POSIX-style path relative to the repo root when possible."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def get_invalid_numba_files() -> set[str]:
    """Get Python files changed since origin/main as normalized relative paths.

    Returns
    -------
    set of str
        Normalized POSIX relative paths of changed Python files.
    """
    subprocess.run(["git", "fetch", "origin", "main"], check=True)

    result = subprocess.run(
        ["git", "diff", "--name-only", "origin/main"],
        check=True,
        capture_output=True,
        text=True,
    )

    return {
        Path(line.strip()).as_posix()
        for line in result.stdout.splitlines()
        if line.strip().endswith(".py")
    }


def custom_get_source_stamp(self) -> tuple[bytes, str]:
    """Return a (sha256_digest, normalized_relpath) stamp for the source file."""
    if getattr(sys, "frozen", False):
        path = sys.executable
    else:
        path = self._py_file
    return (_hash_file_contents(path), _normalize_relpath(path))


def custom_load_index(self):
    """Overwrite load index method for numba.

    Validates cached entries using the full source content hash and checks
    whether the source file's relative path is in ``CHANGED_FILES``.

    Returns
    -------
    dict
        Dictionary of the cached functions, or empty dict if invalid.
    """
    try:
        with open(self._index_path, "rb") as f:
            version = pickle.load(f)
            data = f.read()
    except FileNotFoundError:
        return {}
    if version != self._version:
        return {}
    stamp, overloads = pickle.loads(data)
    source_stamp = self._source_stamp
    if stamp != source_stamp:
        return {}
    if (
        isinstance(source_stamp, tuple)
        and len(source_stamp) == 2
        and source_stamp[1] in CHANGED_FILES
    ):
        return {}
    return overloads


if os.environ.get("CACHING_CICD_RUNNING") == "1":  # pragma: no cover
    # Retry the git fetch and git diff commands in case of failure
    retry = 0
    while retry < 3:
        try:
            CHANGED_FILES = get_invalid_numba_files()
            break
        except subprocess.CalledProcessError:
            retry += 1

    # If the retry count is reached, raise an error
    if retry == 3:
        raise Exception("Failed to get the changed files from git.")

    original_get_source_stamp = (
        numba.core.caching._SourceFileBackedLocatorMixin.get_source_stamp
    )
    numba.core.caching._SourceFileBackedLocatorMixin.get_source_stamp = (
        custom_get_source_stamp  # type: ignore[assignment]
    )

    original_load_index = numba.core.caching.IndexDataCacheFile._load_index
    numba.core.caching.IndexDataCacheFile._load_index = custom_load_index

    # Force all numba functions to be cached
    original_jit = numba.core.decorators._jit  # type: ignore[attr-defined]

    def custom_njit(*args, **kwargs):
        """Force jit to cache.

        This is used for libraries like stumpy that doesn't cache by default. This
        function will force all functions running to be cache'd.
        """
        target = kwargs["targetoptions"]
        # This target can't be cached
        if "no_cpython_wrapper" not in target:
            kwargs["cache"] = True
        return original_jit(*args, **kwargs)

    # Overwrite the jit function with the custom version
    numba.core.decorators._jit = custom_njit  # type: ignore[attr-defined]
