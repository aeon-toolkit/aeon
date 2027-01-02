"""Internal helpers for running joblib tasks and numba parallel code."""

__maintainer__ = []
__all__ = [
    "_run_jobs",
    "_numba_parallel_lock",
    "_NUMBA_PARALLEL_LOCK",
    "_NUMBA_RANDOM_LOCK",
]

import threading
from contextlib import nullcontext

from joblib import Parallel
from numba import get_num_threads, threading_layer

# numba's workqueue threading layer terminates the process when parallel=True
# functions are launched from two Python threads at once. Held around such
# launches by _numba_parallel_lock.
_NUMBA_PARALLEL_LOCK = threading.Lock()

# np.random in compiled numba code uses a thread-local generator, but with
# NUMBA_DISABLE_JIT=1 it is numpy's global RandomState, shared by all Python
# threads. Hold this lock around calls to numba functions that seed np.random
# and draw from it, so concurrent calls do not interleave their draws.
_NUMBA_RANDOM_LOCK = threading.Lock()


def _numba_parallel_lock():
    """Return ``_NUMBA_PARALLEL_LOCK`` if numba's threading layer needs it.

    Only the workqueue layer aborts when parallel launches from different Python
    threads overlap. tbb and omp allow it, so under them a no-op context is
    returned instead of a lock that would only serialise concurrent callers.
    """
    # numba picks the layer when it starts its thread pool, which
    # get_num_threads does if needed. threading_layer raises before that.
    get_num_threads()
    if threading_layer() == "workqueue":
        return _NUMBA_PARALLEL_LOCK
    return nullcontext()


def _run_jobs(tasks, n_jobs, backend=None, prefer=None):
    """Run a list of joblib ``delayed`` tasks, skipping joblib when single-threaded.

    ``tasks`` is an iterable of ``delayed(func)(*args, **kwargs)`` tuples. When
    ``n_jobs == 1`` these are called directly, avoiding joblib's dispatch
    overhead (a ``Parallel`` object plus per-task wrapping) for what is the
    default and dominant case, otherwise they are run in parallel.

    Tasks are consumed in order on both paths, so any random draws made while
    building task arguments happen in the same order sequentially and in
    parallel, keeping results identical between the two.

    Parameters
    ----------
    tasks : iterable of tuple
        Tasks to run, each built with ``joblib.delayed``.
    n_jobs : int
        The number of jobs to run in parallel. Must already be resolved to a
        positive number of processors, e.g. with ``check_n_jobs``.
    backend : str, ParallelBackendBase instance or None, default=None
        The ``backend`` passed to ``joblib.Parallel`` when ``n_jobs != 1``.
    prefer : str or None, default=None
        The ``prefer`` passed to ``joblib.Parallel`` when ``n_jobs != 1``.

    Returns
    -------
    results : list
        The return values of the tasks, in order.
    """
    if n_jobs == 1:
        return [func(*args, **kwargs) for func, args, kwargs in tasks]
    return Parallel(n_jobs=n_jobs, backend=backend, prefer=prefer)(tasks)
