"""Regression tests ensuring imbalance transformers do not retain global RNG."""

import types
from functools import partial

import numpy as np
import pytest

from aeon.transformations.collection.imbalance import (
    ADASYN,
    ESMOTE,
    SMOTE,
    RandomOverSampler,
)


def _assert_no_global_rng(obj, path="estimator", seen=None):
    """Recursively verify that obj holds no reference to np.random.mtrand._rand."""
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return
    seen.add(obj_id)

    assert obj is not np.random.mtrand._rand, (
        f"Retained reference to global np.random.mtrand._rand at {path}"
    )

    if isinstance(obj, (type, types.ModuleType)):
        return

    if isinstance(obj, partial):
        _assert_no_global_rng(obj.args, f"{path}.args", seen)
        _assert_no_global_rng(obj.keywords, f"{path}.keywords", seen)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_global_rng(v, f"{path}[{k!r}]", seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for i, item in enumerate(obj):
            _assert_no_global_rng(item, f"{path}[{i}]", seen)
    elif isinstance(getattr(obj, "__dict__", None), dict):
        for k, v in obj.__dict__.items():
            _assert_no_global_rng(v, f"{path}.{k}", seen)


@pytest.mark.parametrize(
    "transformer",
    [
        RandomOverSampler(),
        SMOTE(n_neighbors=2),
        ADASYN(n_neighbors=2),
        ESMOTE(n_neighbors=2),
    ],
)
def test_imbalance_transformers_do_not_retain_global_rng(transformer):
    """Fitted transformers with random_state=None must not store global RNG."""
    X = np.random.RandomState(0).randn(10, 1, 12)
    y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    transformer.fit_transform(X, y)
    _assert_no_global_rng(transformer, transformer.__class__.__name__)
