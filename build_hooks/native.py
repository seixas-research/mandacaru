"""Build the PyO3 extension while preserving Hatch's project metadata hooks."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

#: The environment variable that builds the extension with the MPI backend (Cargo feature
#: ``mpi``): ``MANDACARU_MPI=1 pip install -e '.[dev]'``. It needs Open MPI 4 or 5 and its
#: ``mpicc`` (``MANDACARU_MPICC`` names another wrapper). Unset, empty or ``0``, the extension is
#: the default build, which links no MPI library; the published wheels are built that way.
MPI_SWITCH = "MANDACARU_MPI"
_ON = ("1", "true", "yes", "on")
_OFF = ("", "0", "false", "no", "off")


def mpi_requested(environ) -> bool:
    """Whether ``MANDACARU_MPI`` asks for the MPI backend; any value that is neither on nor off
    raises, so a misspelled switch does not quietly build the default extension."""
    value = environ.get(MPI_SWITCH, "").strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise RuntimeError(
        f"{MPI_SWITCH}={environ[MPI_SWITCH]!r}: use 1 to build with the MPI backend, or unset it "
        "(or 0) for the default build"
    )


def cargo_command(cargo, manifest, environ) -> list[str]:
    """The ``cargo build`` of the extension: the default build, or with the ``mpi`` feature when
    ``MANDACARU_MPI`` asks for it."""
    command = [cargo, "build", "--locked", "--release", "--manifest-path", str(manifest),
               "--package", "mandacaru-python"]
    if mpi_requested(environ):
        command += ["--features", "mpi"]
    return command


def target_directory(root: Path, platform: str = sys.platform) -> Path:
    """Select ``target-macos`` on macOS when present, keeping ``target`` for Linux/CI."""
    macos_target = root / "target-macos"
    if platform == "darwin" and macos_target.exists():
        return macos_target
    return root / "target"


class NativeBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            return
        root = Path(self.root)
        manifest = root / "Cargo.toml"
        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError("Building Mandacaru from source requires Rust/Cargo; install a platform wheel or install Rust.")
        # Use a target directory owned by the temporary source tree.  This
        # makes the artifact location independent of a user's Cargo config
        # and, crucially, avoids a second `cargo metadata` resolution after a
        # successful build just to discover that location.
        target = target_directory(root)
        env = dict(os.environ, PYO3_PYTHON=sys.executable,
                   CARGO_TARGET_DIR=str(target))
        if env.get("CARGO_BUILD_TARGET"):
            raise RuntimeError("Cross-target wheels are not configured; unset CARGO_BUILD_TARGET for a host build.")
        subprocess.run(cargo_command(cargo, manifest, env), cwd=root, env=env, check=True)
        if sys.platform == "win32":
            filename = "_native.dll"
        elif sys.platform == "darwin":
            filename = "lib_native.dylib"
        else:
            filename = "lib_native.so"
        artifact = target / "release" / filename
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        if not suffix or not artifact.is_file():
            raise RuntimeError(f"Native extension build did not produce {artifact}")
        destination = "mandacaru/_native" + suffix
        if version == "editable":
            # The Python package resolves from src/ in editable mode. Keep the
            # extension beside it. Hatch tags editable descriptors as any, so
            # the descriptor itself must not contain a platform binary.
            build_data["pure_python"] = True
            local = root / "src" / destination
            temporary = local.with_name(local.name + ".tmp")
            try:
                shutil.copyfile(artifact, temporary)
                os.replace(temporary, local)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            build_data["pure_python"] = False
            build_data["infer_tag"] = True
            build_data["force_include"][str(artifact)] = destination
