"""Tests for internal parallel helpers."""

import pytest
from joblib import delayed

from aeon.utils._parallel import (
    _NUMBA_PARALLEL_LOCK,
    _numba_parallel_lock,
    _run_jobs,
)


def _add(left, right):
    return left + right


def test_run_jobs_skips_joblib_for_single_job(monkeypatch):
    """Single-job execution should call delayed tasks directly."""

    def fail_parallel(*args, **kwargs):
        raise AssertionError("Parallel should not be constructed for n_jobs=1")

    monkeypatch.setattr("aeon.utils._parallel.Parallel", fail_parallel)
    tasks = (delayed(_add)(value, 1) for value in range(3))

    assert _run_jobs(tasks, n_jobs=1, prefer="threads") == [1, 2, 3]


@pytest.mark.parametrize("layer", ["workqueue", "omp", "tbb"])
def test_numba_parallel_lock_only_under_workqueue(monkeypatch, layer):
    """Only the workqueue layer, which aborts on overlapping launches, locks."""
    monkeypatch.setattr("aeon.utils._parallel.threading_layer", lambda: layer)

    with _numba_parallel_lock():
        assert _NUMBA_PARALLEL_LOCK.locked() == (layer == "workqueue")

    assert not _NUMBA_PARALLEL_LOCK.locked()
