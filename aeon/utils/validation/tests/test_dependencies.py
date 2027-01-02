"""Test functions in the _dependencies file."""

import io
import sys
from contextlib import redirect_stdout

import pytest

from aeon.utils.validation import _dependencies
from aeon.utils.validation._dependencies import _check_soft_dependencies


def test_check_soft_dependencies_raises_error():
    """Test the _check_soft_dependencies() function."""
    with pytest.raises(ModuleNotFoundError, match=r".* soft dependency .*"):
        _check_soft_dependencies("unavailable_module")

    with pytest.raises(ModuleNotFoundError, match=r".* soft dependency .*"):
        _check_soft_dependencies("unavailable_module_1", "unavailable_module_2")


# Currently just partial testing of soft dep checks.
def test__check_soft_dependencies():
    """Test _check_soft_dependencies function."""
    with pytest.raises(TypeError, match="packages must be str or tuple of str"):
        _check_soft_dependencies((1, 2, 3))
    with pytest.raises(TypeError, match="package_import_alias must be a dict"):
        _check_soft_dependencies("tslearn", package_import_alias="alias")
    with pytest.raises(TypeError, match="must be a dict with str keys"):
        _check_soft_dependencies("tslearn", package_import_alias={1: "1", 2: "2"})
    with pytest.raises(TypeError, match="must be a dict with str keys and values"):
        _check_soft_dependencies("tslearn", package_import_alias={"1": 1, "2": 2})
    with pytest.raises(ModuleNotFoundError, match="No module named 'FOOBAR'"):
        _check_soft_dependencies("FOOBAR")
    with pytest.raises(ModuleNotFoundError, match="No module named 'FOOBAR'"):
        _check_soft_dependencies("FOOBAR", suppress_import_stdout=True)
    with pytest.raises(ModuleNotFoundError, match="FOOBAR requires package 'FOOBAR'"):
        _check_soft_dependencies("FOOBAR", obj="FOOBAR")
    with pytest.raises(RuntimeError, match="severity argument must be "):
        _check_soft_dependencies("FOOBAR", severity="FOOBAR")
    assert not _check_soft_dependencies("FOOBAR", severity="none")
    with pytest.warns(UserWarning, match="No module named 'FOOBAR'"):
        _check_soft_dependencies("FOOBAR", severity="warning")


@pytest.mark.parametrize("severity", ["error", "warning", "none"])
def test_check_soft_dependencies_restores_stdout_on_missing_module(severity):
    """Test suppress_import_stdout restores sys.stdout when import fails."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        if severity == "error":
            with pytest.raises(ModuleNotFoundError, match="No module named 'FOOBAR'"):
                _check_soft_dependencies(
                    "FOOBAR", severity=severity, suppress_import_stdout=True
                )
        elif severity == "warning":
            with pytest.warns(UserWarning, match="No module named 'FOOBAR'"):
                assert not _check_soft_dependencies(
                    "FOOBAR", severity=severity, suppress_import_stdout=True
                )
        else:
            assert not _check_soft_dependencies(
                "FOOBAR", severity=severity, suppress_import_stdout=True
            )
        assert sys.stdout is buf
        sys.stdout.write("after\n")

    assert buf.getvalue() == "after\n"


def test_check_soft_dependencies_preserves_stdout_redirect_on_success(monkeypatch):
    """Test suppress_import_stdout suppresses import output and restores sys.stdout."""

    def _noisy_import(name):
        sys.stdout.write("noisy import output\n")
        return object()

    monkeypatch.setattr(_dependencies, "import_module", _noisy_import)

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert _check_soft_dependencies("noisy_pkg", suppress_import_stdout=True)
        assert sys.stdout is buf
        sys.stdout.write("after\n")

    assert buf.getvalue() == "after\n"


def test_check_soft_dependencies_restores_stdout_on_unexpected_error(monkeypatch):
    """Test suppress_import_stdout restores sys.stdout on non-ModuleNotFoundError."""

    def _failing_import(name):
        raise RuntimeError("boom")

    monkeypatch.setattr(_dependencies, "import_module", _failing_import)

    buf = io.StringIO()
    with redirect_stdout(buf):
        with pytest.raises(RuntimeError, match="boom"):
            _check_soft_dependencies("broken_pkg", suppress_import_stdout=True)
        assert sys.stdout is buf
