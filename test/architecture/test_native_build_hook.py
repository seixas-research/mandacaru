"""The build hook builds the default extension, and the MPI one only when asked.

The hook is loaded from its file with a stand-in for the build backend (which is not a runtime
dependency): only the assembly of the ``cargo`` command is under test, never a build.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[2] / "build_hooks" / "native.py"
INTERFACE = "hatchling.builders.hooks.plugin.interface"


@pytest.fixture
def hook(monkeypatch):
    parts = INTERFACE.split(".")
    for end in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:end]), types.ModuleType(".".join(parts[:end])))
    sys.modules[INTERFACE].BuildHookInterface = object
    spec = importlib.util.spec_from_file_location("native_build_hook", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_default_build_has_no_mpi_feature(hook):
    for environ in ({}, {"MANDACARU_MPI": ""}, {"MANDACARU_MPI": "0"}, {"MANDACARU_MPI": "off"}):
        command = hook.cargo_command("cargo", "Cargo.toml", environ)
        assert command[:3] == ["cargo", "build", "--locked"]
        assert "--release" in command and command[-2:] == ["--package", "mandacaru-python"]
        assert "--features" not in command, environ


def test_the_switch_builds_with_the_mpi_feature(hook):
    for value in ("1", "true", "YES", " on "):
        command = hook.cargo_command("cargo", "Cargo.toml", {"MANDACARU_MPI": value})
        assert command[-2:] == ["--features", "mpi"], value


def test_a_misspelled_switch_raises_instead_of_building_the_default(hook):
    with pytest.raises(RuntimeError, match="MANDACARU_MPI='maybe'"):
        hook.cargo_command("cargo", "Cargo.toml", {"MANDACARU_MPI": "maybe"})


def test_target_directory_uses_target_macos_on_darwin_when_present(hook, tmp_path):
    assert hook.target_directory(tmp_path, platform="darwin") == tmp_path / "target"
    macos_target = tmp_path / "target-macos"
    macos_target.mkdir()
    assert hook.target_directory(tmp_path, platform="darwin") == macos_target
    assert hook.target_directory(tmp_path, platform="linux") == tmp_path / "target"
