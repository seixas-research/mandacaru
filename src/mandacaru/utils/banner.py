# -*- coding: utf-8 -*-
# file: utils/banner.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Start-up banner: version, host and dependency information.

:func:`lines` renders the banner plus the runtime environment (platform, Python
and key dependency versions) as a list of text lines, and :func:`show` writes
them to **standard output**.  The variational drivers call ``show`` at the start
of a run -- before anything is written to the structured ``output.txt`` log --
so the console always opens with the provenance of the calculation, and
:class:`~mandacaru.utils.logging.Logger` writes the same lines once at
the top of the log file, so a log kept from a long run carries its own
provenance.

Output goes to ``sys.stdout`` through :func:`_write` (not the built-in ``print``),
and every dependency version is looked up defensively, from the installed
metadata and without importing the package, so a missing optional package
never breaks the banner.
"""

from __future__ import annotations

import getpass, importlib.metadata, importlib.util, os, platform, sys
from socket import gethostname

from ..version import __version__


#: The "MANDACARU" wordmark, in Unicode block elements (U+2580 upper half,
#: U+2584 lower half, U+2588 full block): three rows, 57 columns.
WORDMARK = (
    "██▄  ▄██  ▄▄▄  ▄▄  ▄▄ ▄▄▄▄   ▄▄▄   ▄▄▄▄  ▄▄▄  ▄▄▄▄  ▄▄ ▄▄",
    "██ ▀▀ ██ ██▀██ ███▄██ ██▀██ ██▀██ ██▀▀▀ ██▀██ ██▄█▄ ██ ██",
    "██    ██ ██▀██ ██ ▀██ ████▀ ██▀██ ▀████ ██▀██ ██ ██ ▀███▀",
)

#: Left margin of the wordmark: it centers the 57 columns under the 65-column
#: rule and lines up with the indented block below it.
INDENT = "    "
_DEPS = ("ase", "numpy", "scipy", "matplotlib", "qiskit")


def _write(line: str = "") -> None:
    """Write one line to standard output without failing on non-UTF-8 locales."""
    text = f"{line}\n"
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))


def _dep(name: str) -> tuple[str, str]:
    """``(version, directory)`` of an installed dependency, or ``("n/a", "")`` without importing it."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return "n/a", ""
    if spec is None:
        return "n/a", ""
    try:
        return importlib.metadata.version(name), os.path.dirname(spec.origin or "")
    except importlib.metadata.PackageNotFoundError:
        return "n/a", os.path.dirname(spec.origin or "")


def _username() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get("USER", "?")


def _tree(rows: list[str]) -> list[str]:
    return [*(f"├── {row}" for row in rows[:-1]), f"└── {rows[-1]}"] if rows else []


def _native_libraries() -> list[str]:
    """Formatted ``Native Libraries:`` rows without importing heavy Python packages."""
    try:
        from .. import _native
        backend, blas_path = _native.math_backend()
        core_path, mpi = getattr(_native, "__file__", "") or "", "enabled" if _native.HAS_MPI else "disabled"
    except Exception:
        return [f"{'Rust core:':<20s} unavailable", f"{'BLAS / LAPACK:':<20s} n/a"]
    loc = f" [{blas_path}]" if blas_path else ""
    return [f"{'Rust core:':<20s} mandacaru._native [{core_path}]", f"{'BLAS / LAPACK:':<20s} {backend}{loc}", f"{'MPI:':<20s} {mpi}"]


def lines() -> list[str]:
    """The banner and environment block, as a list of lines (no line endings)."""
    header = "\n".join(f"{INDENT}{row}" for row in WORDMARK)
    out = f"""
{header}

-----------------------------------------------------------------
    version:       {__version__}
    developed by:  Leandro Seixas Rocha
    website:       https://mandacaru.seixas.dev
    repository:    https://github.com/seixas-research/mandacaru
-----------------------------------------------------------------

System:
├── architecture: {platform.machine()}
├── platform:     {platform.system()}
├── user:         {_username()}
├── hostname:     {gethostname()}
├── cwd:          {os.getcwd()}
└── PID:          {os.getpid()}

Python:
├── version:    {sys.version.splitlines()[0]}
└── executable: {sys.executable}

Dependencies:""".splitlines()
    dep_rows = [f"{f'{n} version:':<20s} {v:<10s} [{p}]" for n in _DEPS for v, p in (_dep(n),)]
    return [*out, *_tree(dep_rows), "", "Native Libraries:", *_tree(_native_libraries()), ""]


def show() -> None:
    """Write the Mandacaru banner and environment information to standard output."""
    for line in lines():
        _write(line)
