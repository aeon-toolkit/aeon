"""Tests for atomic checkpoint persistence and scheduling."""

import json
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from aeon import __version__
from aeon.base import CheckpointableMixin
from aeon.base._checkpoint import _CHECKPOINT_FORMAT_VERSION
from aeon.classification.convolution_based import Arsenal
from aeon.testing.mock_estimators import MockClassifierFullTags


class _Checkpointable(CheckpointableMixin, MockClassifierFullTags):
    """Small estimator with explicit safe continuation state."""

    _tags = {"capability:checkpointing": True}

    def __init__(self, checkpoint_path=None, checkpoint_interval=None):
        self.checkpoint_path = checkpoint_path
        self.checkpoint_interval = checkpoint_interval
        super().__init__()

    def _fit(self, X, y):
        super()._fit(X, y)
        self._checkpoint_ready = True
        return self

    def _resume_fit(self, X, y):
        return self._fit(X, y)


def _ready_estimator():
    estimator = _Checkpointable()
    estimator._checkpoint_ready = True
    estimator.completed_ = [1, 2, 3]
    return estimator


def _update_checkpoint_metadata(path, **changes):
    with path.open("rb") as file:
        metadata = json.loads(file.readline())
        body = file.read()
    metadata.update(changes)
    with path.open("wb") as file:
        file.write(json.dumps(metadata).encode("utf-8") + b"\n")
        file.write(body)


def test_checkpoint_round_trip(tmp_path):
    """A restored estimator keeps its path and has independent state."""
    estimator = _ready_estimator()
    path = tmp_path / "checkpoint.pkl"
    estimator.checkpoint_path = path
    estimator.save_checkpoint(str(path))
    restored = _Checkpointable.load_checkpoint(path)
    assert restored.checkpoint_path == path
    assert restored.completed_ == estimator.completed_
    restored.completed_.append(4)
    assert estimator.completed_ == [1, 2, 3]


@pytest.mark.parametrize("method", ["fit_predict", "fit_predict_proba"])
def test_only_full_fit_writes_checkpoint(tmp_path, method):
    """Default cross-validation folds must leave the full model's file alone."""
    y = np.tile([0, 1], 4)
    X = np.arange(len(y) * 3).reshape(len(y), 1, -1)
    path = tmp_path / "full.pkl"
    classifier = _Checkpointable(checkpoint_path=path, checkpoint_interval=1)
    with patch.object(
        _Checkpointable,
        "save_checkpoint",
        autospec=True,
        side_effect=_Checkpointable.save_checkpoint,
    ) as save:
        getattr(classifier, method)(X, y, cv_size=2)
    save.assert_called_once_with(classifier, path)
    assert _Checkpointable.load_checkpoint(path).metadata_["n_cases"] == len(y)


def test_unsupported_resume_keeps_classifier_fitted():
    """A classifier without resumable train estimates remains usable."""
    y = np.array([0, 1, 0, 1])
    X = np.arange(len(y) * 3).reshape(len(y), 1, -1)
    classifier = _Checkpointable().fit(X, y)
    expected = classifier.predict(X)
    with pytest.raises(NotImplementedError, match="train estimates"):
        classifier.resume_fit_predict_proba(X, y)
    np.testing.assert_array_equal(classifier.predict(X), expected)


@pytest.mark.parametrize("layout", ["strided", "fortran", "np-list"])
def test_resume_accepts_equivalent_memory_layouts(layout):
    """Memory layout may change when reloading the same training data."""
    y = np.tile([0, 0, 1, 1], 2)[::2]
    X = np.arange(len(y) * 2 * 6).reshape(len(y), 2, -1)[:, :, ::2]
    if layout == "fortran":
        X = np.asfortranarray(X)
    elif layout == "np-list":
        X = [case[:, : 2 + i % 2] for i, case in enumerate(X)]
    classifier = _Checkpointable().fit(X, y)
    reloaded = [case.copy() for case in X] if isinstance(X, list) else X.copy()
    classifier.resume_fit(reloaded, y.copy())
    with pytest.raises(ValueError, match="X and y"):
        classifier.resume_fit(reloaded, y.astype(float))


@pytest.mark.parametrize("failure", ["serialisation", "replace"])
def test_failed_save_preserves_checkpoint(tmp_path, failure):
    """A failed save preserves the previous file and removes temporary files."""
    estimator = _ready_estimator()
    path = tmp_path / "checkpoint.pkl"
    estimator.save_checkpoint(path)
    original = path.read_bytes()
    if failure == "serialisation":
        estimator.unpickleable_ = lambda: None
        with pytest.raises((AttributeError, pickle.PicklingError)):
            estimator.save_checkpoint(path)
    else:
        with patch("aeon.base._checkpoint.os.replace", side_effect=OSError("disk")):
            with pytest.raises(OSError, match="disk"):
                estimator.save_checkpoint(path)
    assert path.read_bytes() == original
    assert _Checkpointable.load_checkpoint(path).completed_ == [1, 2, 3]
    assert list(tmp_path.iterdir()) == [path]


def test_read_checkpoint_metadata(tmp_path):
    """The public reader returns the raw JSON header without unpickling."""
    path = tmp_path / "checkpoint.pkl"
    estimator = _ready_estimator()
    estimator._checkpoint_parameter_signature = "a-parameter-hash"
    estimator.save_checkpoint(path)

    with path.open("rb") as file:
        metadata = json.loads(file.readline())

    with patch("aeon.base._checkpoint.pickle.load") as load:
        assert CheckpointableMixin.read_checkpoint_metadata(path) == metadata
        load.assert_not_called()

    assert metadata["format_version"] == _CHECKPOINT_FORMAT_VERSION
    assert metadata["aeon_version"] == __version__
    assert metadata["estimator_class"].endswith("_Checkpointable")
    assert metadata["parameter_signature"] == "a-parameter-hash"


def test_checkpoint_version_mismatch_warns_and_loads(tmp_path):
    """A checkpoint from another aeon version warns but is still restored."""
    path = tmp_path / "checkpoint.pkl"
    _ready_estimator().save_checkpoint(path)
    _update_checkpoint_metadata(path, aeon_version="0.0.0")

    with pytest.warns(UserWarning, match="0.0.0") as record:
        restored = _Checkpointable.load_checkpoint(path)

    assert restored.completed_ == [1, 2, 3]
    assert __version__ in str(record[0].message)


def test_read_checkpoint_metadata_inspects_unloadable(tmp_path):
    """A checkpoint that cannot be loaded here can still be inspected."""
    path = tmp_path / "checkpoint.pkl"
    _ready_estimator().save_checkpoint(path)
    _update_checkpoint_metadata(path, format_version=999, aeon_version="0.0.0")

    with pytest.raises(ValueError, match="format version"):
        _Checkpointable.load_checkpoint(path)
    assert CheckpointableMixin.read_checkpoint_metadata(path)["aeon_version"] == "0.0.0"


def test_checkpoint_rejects_incomplete_header(tmp_path):
    """A JSON object without checkpoint metadata is not a valid header."""
    path = tmp_path / "checkpoint.pkl"
    path.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="missing required fields"):
        CheckpointableMixin.read_checkpoint_metadata(path)


def test_checkpoint_rejects_boolean_version(tmp_path):
    """A JSON boolean must not be treated as checkpoint format version one."""
    path = tmp_path / "checkpoint.pkl"
    _ready_estimator().save_checkpoint(path)
    _update_checkpoint_metadata(path, format_version=True)
    with pytest.raises(ValueError, match="format version"):
        _Checkpointable.load_checkpoint(path)


def test_checkpoint_rejects_non_json_header(tmp_path):
    """A file without a JSON header is refused before anything is unpickled."""
    path = tmp_path / "checkpoint.pkl"
    with path.open("wb") as file:
        pickle.dump({"format_version": 1}, file)
        pickle.dump(_ready_estimator(), file)

    with patch("aeon.base._checkpoint.pickle.load") as load:
        with pytest.raises(ValueError, match="JSON"):
            _Checkpointable.load_checkpoint(path)
        load.assert_not_called()


def test_checkpoint_rejects_wrong_class(tmp_path):
    """Loading via an unrelated estimator type fails clearly."""
    path = tmp_path / "checkpoint.pkl"
    _ready_estimator().save_checkpoint(path)
    with pytest.raises(TypeError):
        Arsenal.load_checkpoint(path)


def test_checkpoint_requires_safe_pickleable_state(tmp_path):
    """Respect cant_pickle and reject absent or in-flight state."""
    estimator = _ready_estimator()
    estimator.set_tags(cant_pickle=True)
    with pytest.raises(ValueError, match="cant_pickle"):
        estimator.save_checkpoint(tmp_path / "checkpoint.pkl")
    estimator.set_tags(cant_pickle=False)
    estimator._checkpoint_ready = False
    with pytest.raises(ValueError, match="safe continuation"):
        estimator.save_checkpoint(tmp_path / "checkpoint.pkl")


def test_checkpoint_timer(tmp_path):
    """Intervals are in minutes and restarted for each invocation."""
    estimator = _ready_estimator()
    estimator.checkpoint_path = tmp_path / "checkpoint.pkl"
    estimator.checkpoint_interval = 2
    with patch("aeon.base._checkpoint.time.monotonic", return_value=10):
        estimator._start_checkpoint_timer()
    with patch.object(estimator, "save_checkpoint") as save:
        with patch("aeon.base._checkpoint.time.monotonic", return_value=129):
            estimator._checkpoint_if_due()
            save.assert_not_called()
        with patch("aeon.base._checkpoint.time.monotonic", return_value=130):
            estimator._checkpoint_if_due()
            save.assert_called_once_with(estimator.checkpoint_path)
        with patch("aeon.base._checkpoint.time.monotonic", return_value=200):
            estimator._start_checkpoint_timer()
        save.reset_mock()
        with patch("aeon.base._checkpoint.time.monotonic", return_value=250):
            estimator._checkpoint_if_due()
            save.assert_not_called()
            estimator._checkpoint_if_due(force=True)
            save.assert_called_once()


@pytest.mark.parametrize("interval", [-1, 0, float("inf"), float("nan"), True, "1"])
def test_invalid_checkpoint_interval(interval):
    """Invalid checkpoint intervals fail before training begins."""
    estimator = _ready_estimator()
    estimator.checkpoint_path = None
    estimator.checkpoint_interval = interval
    with pytest.raises(ValueError, match="checkpoint_interval"):
        estimator._start_checkpoint_timer()
