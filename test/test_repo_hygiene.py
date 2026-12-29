# -*- coding: utf-8 -*-
# file: test/test_repo_hygiene.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Nothing generated may ever land in the repository root.

Files are checked strictly: the root holds exactly ``ROOT_ALLOWED``.
Directories may additionally be anything ``.gitignore`` excludes, since git
cannot commit those -- that is what the rule protects against.

Every example writes its outputs under its category's ``examples/<category>/data/``
(or a pytest ``tmp_path``); the repository root holds only the files listed
in ``ROOT_ALLOWED``.  This test fails the suite the moment a stray file
appears there, and it also inspects every example for a file written with a
bare relative path (which lands in whatever directory the script was run
from -- the way the leak happened once).
"""

import fnmatch
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The only files that may live in the repository root.
ROOT_ALLOWED = {".gitignore", ".readthedocs.yaml", "CLAUDE.md",
                "HISTORY.md",
                "LICENSE", "README.md", "TODO.md",
                "VERSION_DESCRIPTION.md",
                "Cargo.toml", "Cargo.lock",
                "pyproject.toml"}

#: The development plans (DFT, PAW-LCAO datasets, VALSQA, diffuse functions):
#: one folder, git-ignored like the plans were, and held to the same rules as
#: the tracked files (:func:`test_no_file_names_another_code`).
DEV_PLAN_DIR = "dev_plan"
def gitignore_patterns():
    """Directory patterns ``.gitignore`` excludes (negations not supported)."""
    path = os.path.join(REPO, ".gitignore")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    return [line.rstrip("/").lstrip("/") for line in lines
            if line and not line.startswith(("#", "!"))]


def is_git_ignored(name: str) -> bool:
    """Whether ``.gitignore`` excludes a root entry of this name."""
    return any(fnmatch.fnmatch(name, pattern)
               for pattern in gitignore_patterns())


#: Directories that may live in the repository root.
ROOT_DIRS_ALLOWED = {".git", ".claude", ".github", "docs", "examples", "plan",
                     DEV_PLAN_DIR, "crates", "build_hooks", "scripts",
                     "latex", "logo", "user_guide",
                     "src", "test", "dist", "build", ".pytest_cache",
                     ".ruff_cache", ".mypy_cache", "mandacaru.egg-info"}

# A write target given as a bare quoted file name (no directory join).
_BARE_WRITE = re.compile(
    r"""(?:savefig|open|to_csv|savetxt|np\.save|json\.dump)\(\s*["']([^"'/\\]+\.[A-Za-z0-9]+)["']""")


def test_the_development_plans_live_in_their_folder():
    """``BLOCH_VQE_PLAN.md``, ``PAW_SAGA.md``, ``VALSQA_PLAN.md`` and the other
    plans are in ``dev_plan/``, not in the root, and the folder holds only
    Markdown."""
    folder = os.path.join(REPO, DEV_PLAN_DIR)
    if not os.path.isdir(folder):
        pytest.skip("no dev_plan/ folder in this checkout")
    others = sorted(name for _dirpath, _dirs, names in os.walk(folder)
                    for name in names
                    if not name.endswith(".md") and not name.startswith(".DS"))
    assert not others, f"dev_plan/ holds non-Markdown files: {others}"
    assert not any(name.endswith("_PLAN.md") or name == "PAW_SAGA.md"
                   for name in os.listdir(REPO)), \
        "a development plan is in the repository root; move it to dev_plan/"


def test_repository_root_holds_only_the_known_files():
    stray = sorted(name for name in os.listdir(REPO)
                   if os.path.isfile(os.path.join(REPO, name))
                   and name not in ROOT_ALLOWED and not name.startswith(".DS"))
    assert not stray, (
        f"generated files leaked into the repository root: {stray}. "
        "Outputs belong under examples/<category>/data/ (or a tmp_path in tests); "
        "delete them and fix whatever wrote them.")


def test_repository_root_holds_only_the_known_directories():
    """Only the source tree plus build/cache directories git already ignores.

    A git-ignored directory (``dist``, a tool's scratch folder) can never be
    committed, so it cannot leak; an *unignored* one is a real stray.
    """
    stray = sorted(name for name in os.listdir(REPO)
                   if os.path.isdir(os.path.join(REPO, name))
                   and name not in ROOT_DIRS_ALLOWED
                   and not is_git_ignored(name))
    assert not stray, (
        f"unexpected directories in the repository root: {stray}. "
        "Generated output belongs under examples/<category>/data/ (or a tmp_path); "
        "add a deliberate scratch directory to .gitignore.")


@pytest.mark.parametrize("script", sorted(
    os.path.join(dirpath, name)
    for dirpath, _dirs, names in os.walk(os.path.join(REPO, "examples"))
    for name in names if name.endswith(".py")))
def test_examples_never_write_with_a_bare_relative_path(script):
    with open(script, encoding="utf-8") as fh:
        source = fh.read()
    hits = [m.group(1) for m in _BARE_WRITE.finditer(source)]
    assert not hits, (
        f"{os.path.relpath(script, REPO)} writes {hits} with a bare relative "
        "path, which lands in the current working directory; build the path "
        "from the script's own location (os.path.join(DATA, ...)).")


#: Names of other electronic-structure codes, which no file may carry: a
#: scheme or option is named by what it does, never by the code that
#: popularized it.  Spelled reversed so this file does not carry them either.
_FOREIGN_CODES = tuple(name[::-1] for name in ("wapg", "atseis", "psav"))
#: The only files allowed to name them: the harness rules and the gitignored
#: development log.
_MAY_NAME_CODES = {"CLAUDE.md", "HISTORY.md"}


def _repository_files():
    """Tracked files plus untracked ones git does not ignore."""
    import subprocess

    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO, capture_output=True, check=True).stdout
    files = {name for name in listed.decode().split("\0") if name}
    # The development plans are git-ignored but written by hand like the
    # rest, so they are checked too.
    plans = os.path.join(REPO, DEV_PLAN_DIR)
    for dirpath, _dirs, names in os.walk(plans):
        files.update(os.path.relpath(os.path.join(dirpath, name), REPO)
                     for name in names)
    return sorted(files)


def test_no_file_names_another_code():
    pattern = re.compile("|".join(_FOREIGN_CODES).encode(), re.IGNORECASE)
    hits = []
    for name in _repository_files():
        path = os.path.join(REPO, name)
        if name in _MAY_NAME_CODES or not os.path.isfile(path):
            continue
        if pattern.search(name.encode()):
            hits.append(name)
            continue
        with open(path, "rb") as fh:
            content = fh.read()
        # Binary data (images, Parquet, trajectories) can match four letters
        # by chance; the rule is about what people write.
        if b"\0" not in content and pattern.search(content):
            hits.append(name)
    assert not hits, (
        f"files naming another electronic-structure code: {hits}. Name a "
        "scheme by what it does (CLAUDE.md hard rule).")


#: The ceiling no test may reach, in seconds (the 10-minute rule; ``conftest.HARD_LIMIT_S``
#: enforces it on the Python side at run time).
CEILING_S = 600.0

#: An ``#[ignore ...]`` attribute that starts a line, with its optional reason string (which
#: may span lines and hold escaped quotes).
_IGNORE_START = re.compile(r"^[ \t]*#\[ignore\b", re.MULTILINE)
_IGNORE_FULL = re.compile(
    r'^[ \t]*#\[ignore\b\s*(?:=\s*"((?:[^"\\]|\\.)*)")?\s*\]', re.MULTILINE | re.DOTALL)
#: A recorded runtime: a digit-written number and a unit (``25 s``, ``~15 min``, ``about 1.5
#: hours``).  Spelled-out amounts ("two minutes", "several minutes") are not a recorded time.
_RECORDED_TIME = re.compile(
    r"(?<![\w.^,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|min|mins|minutes?|h|hr|hrs|hours?)\b")
_UNIT_SECONDS = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
                 "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
                 "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0}


def recorded_seconds(reason: str) -> list[float]:
    """Every runtime a reason string records, in seconds (minutes and hours converted)."""
    return [float(number.replace(",", "")) * _UNIT_SECONDS[unit]
            for number, unit in _RECORDED_TIME.findall(reason)]


def _rust_ignores():
    """``(file, line, reason or None, understood)`` of every ``#[ignore ...]`` under ``crates/``."""
    found = []
    for dirpath, _dirs, names in os.walk(os.path.join(REPO, "crates")):
        for name in sorted(names):
            if not name.endswith(".rs"):
                continue
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
            understood = {m.start(): m for m in _IGNORE_FULL.finditer(text)}
            for start in _IGNORE_START.finditer(text):
                line = text.count("\n", 0, start.start()) + 1
                match = understood.get(start.start())
                found.append((os.path.relpath(path, REPO), line,
                              match.group(1) if match else None, match is not None))
    return found


def test_the_recorded_time_parser_reads_seconds_minutes_and_hours():
    assert recorded_seconds("slow: 91 s (measured 2026-11-22)") == [91.0]
    assert recorded_seconds("slow (~15 min); run: cargo test") == [900.0]
    assert recorded_seconds("slow: about 12 minutes of SCF") == [720.0]
    assert recorded_seconds("takes about 10 minutes") == [600.0]
    assert recorded_seconds("slow: 1.5 hours") == [5400.0]
    assert recorded_seconds("slow: 2 h") == [7200.0]
    assert recorded_seconds("slow: 1,500 s") == [1500.0]
    assert recorded_seconds("slow: 4^3 meshes, h=0.25 ws spacing, two minutes") == []


def test_no_rust_test_exceeds_ten_minutes():
    """No Rust test may carry a recorded runtime >= 600 s (10 minutes), whether the reason
    writes it in seconds, minutes or hours, on one line or several."""
    offenders = [f"{path}:{line}: {max(recorded_seconds(reason)):.0f} s"
                 for path, line, reason, _ok in _rust_ignores()
                 if reason and recorded_seconds(reason)
                 and max(recorded_seconds(reason)) >= CEILING_S]
    assert not offenders, (
        f"Rust tests recorded at the 10-minute (600 s) ceiling or above: {offenders}. "
        "Shrink them or delete them.")
