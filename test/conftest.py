# -*- coding: utf-8 -*-
# file: test/conftest.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Resource monitoring for the test suite.

Every test under ``test/`` is timed (setup + call + teardown) and the process
peak RSS (``resource.getrusage(RUSAGE_SELF).ru_maxrss``) is read after it.  A
summary table -- the :data:`TERMINAL_ROWS` slowest tests -- is printed at the
end of the session (in the terminal summary, and with ``pytest -s``), and the
complete table is written to ``test/.resource_report.txt``.

Budget a default run must stay within (the report flags any breach; shrink the
grid or the cell of the offending test rather than the limits):

* every single test  < :data:`TEST_LIMIT_S` (90 s), or < :data:`HEAVY_TEST_LIMIT_S`
  (240 s) for a test of a case expected to take longer (a :data:`HEAVY_MARKERS` word in
  its node id: HSE06, spin-orbit or spinor, supercells, large systems, embedding), or
  < :data:`PAW_DATASET_TEST_LIMIT_S` (240 s) for a PAW dataset test (a node id under
  ``test/pseudopotentials/``),
* the whole session  < :data:`SESSION_LIMIT_S` (900 s),
* peak RSS           < :data:`RSS_LIMIT_GB` (4 GB), or < :data:`PAW_DATASET_RSS_LIMIT_GB`
  (6 GB) in a session that ran a PAW dataset test.

Beyond that report sits a rule that is enforced, on every run, the ``slow``
tier included: no test takes :data:`HARD_LIMIT_S` (10 minutes) or more.  A
test still running at that mark fails with :class:`TimeLimitExceeded` (the
timer covers its setup, call and teardown), and the session exit status is
nonzero if any test's measured wall time reached it.  Shrink or delete a test
that does; a longer limit is not an option.
"""

from __future__ import annotations

import contextlib
import faulthandler
import os
import re
import resource
import signal
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import pytest

# The shared store of recorded chain proposals: every VASQA / VALSQA run
# records into it by default, so a test run under a shell that sets it would
# fill the user's training data with test chains.  Tests that need a store
# set their own with monkeypatch.
os.environ.pop("MANDACARU_PROPOSAL_DATA", None)

#: The clock, bound at import: a test that patches ``time.perf_counter`` (the profiling tests
#: feed it a fixed sequence) must not feed the harness's own timers.
_now = time.perf_counter

#: The per-test budget (owner order 2026-12-29: "We will increase the time budget for testing,
#: especially for cases that are expected to take longer, such as larger systems, calculations
#: with SOC, HSE06, or supercells"; was 60 s).
TEST_LIMIT_S = 90.0
#: The per-test budget of a case expected to take longer (owner order 2026-12-29; it replaces
#: the 90 s budgets of HSE06 and of projection-based embedding tests).
HEAVY_TEST_LIMIT_S = 240.0
#: Node-id substrings that mark such a case (matched case-insensitively): the HSE06
#: functional, spin-orbit coupling (``spin_orbit``, ``spinor``), supercells, large systems
#: and projection-based embedding.
HEAVY_MARKERS = ("hse06", "spin_orbit", "spin-orbit", "spinor", "supercell", "large",
                 "embedding")
#: Node-id words (whole tokens between non-alphanumerics) that mark such a case: ``soc`` is too
#: short to match as a substring.
HEAVY_TOKENS = frozenset({"soc"})
#: The per-test budget of a PAW dataset test, a node id under ``test/pseudopotentials/``
#: (owner order 2026-12-17: "We'll increase the test execution time budget when testing PAWs
#: and also increase the RAM memory limit within this budget"; 120 s, raised with the other
#: long cases by the order of 2026-12-29).
PAW_DATASET_TEST_LIMIT_S = 240.0
#: The node-id prefix of a PAW dataset test.
PAW_DATASET_SCOPE = "test/pseudopotentials/"
#: The whole suite in one session, float32 cases included (360 s, then 500 s by the owner; 900 s
#: since the owner order of 2026-12-29 raised the test budgets).
SESSION_LIMIT_S = 900.0
RSS_LIMIT_GB = 4.0
#: The peak RSS of a session that ran a PAW dataset test (owner order 2026-12-17), held at the
#: machine's 6 GB budget for one run.
PAW_DATASET_RSS_LIMIT_GB = 6.0
#: The 10-minute rule: a hard ceiling for every test, slow tier included.
HARD_LIMIT_S = 600.0
#: Grace before the watchdog ends a process stuck inside native code, where the
#: Python-level timer cannot interrupt (it fires once the call returns).
WATCHDOG_GRACE_S = 30.0
#: Rows of the per-test table shown in the terminal (the file has them all).
TERMINAL_ROWS = 25

REPORT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           ".resource_report.txt")


def limit_for(nodeid: str) -> float:
    """The per-test budget of ``nodeid``.

    :data:`HEAVY_TEST_LIMIT_S` when it is a case expected to take longer
    (:func:`is_heavy_test`), :data:`PAW_DATASET_TEST_LIMIT_S` when it is a PAW dataset test,
    :data:`TEST_LIMIT_S` otherwise.
    """
    if is_heavy_test(nodeid):
        return HEAVY_TEST_LIMIT_S
    if is_paw_dataset_test(nodeid):
        return PAW_DATASET_TEST_LIMIT_S
    return TEST_LIMIT_S


def is_heavy_test(nodeid: str) -> bool:
    """Whether ``nodeid`` names a case expected to take longer (:data:`HEAVY_MARKERS`,
    :data:`HEAVY_TOKENS`)."""
    name = nodeid.lower()
    return (any(marker in name for marker in HEAVY_MARKERS)
            or not HEAVY_TOKENS.isdisjoint(re.split(r"[^a-z0-9]+", name)))


def is_paw_dataset_test(nodeid: str) -> bool:
    """Whether ``nodeid`` is a PAW dataset test (:data:`PAW_DATASET_SCOPE`)."""
    return nodeid.replace("\\", "/").startswith(PAW_DATASET_SCOPE)


def rss_limit_gb(nodeids) -> float:
    """The peak-RSS budget of a session that ran ``nodeids``."""
    return (PAW_DATASET_RSS_LIMIT_GB if any(is_paw_dataset_test(n) for n in nodeids)
            else RSS_LIMIT_GB)


def peak_rss_bytes() -> int:
    """Process peak resident set size in bytes (macOS reports bytes, Linux KiB)."""
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maxrss if sys.platform == "darwin" else maxrss * 1024)


class ResourceLog:
    """Per-test wall time and the peak RSS observed after each test."""

    def __init__(self):
        self.records: list[tuple[str, float, int]] = []
        self.session_start = _now()
        self.session_wall: float | None = None

    def add(self, nodeid: str, seconds: float):
        self.records.append((nodeid, seconds, peak_rss_bytes()))

    def finish(self):
        self.session_wall = _now() - self.session_start

    @property
    def peak_rss(self) -> int:
        return max((rss for _n, _s, rss in self.records), default=peak_rss_bytes())

    def table(self, rows: int | None = None) -> str:
        """The report; ``rows`` limits the per-test table to the slowest ones."""
        total = self.session_wall if self.session_wall is not None else \
            _now() - self.session_start
        width = max((len(n) for n, _s, _r in self.records), default=20)
        width = min(max(width, 20), 96)
        shown = sorted(self.records, key=lambda r: -r[1])
        if rows is not None:
            shown = shown[:rows]
        title = "Test-suite resource report" + (
            f" ({len(shown)} slowest of {len(self.records)} tests)"
            if rows is not None and len(shown) < len(self.records) else "")
        lines = ["", title,
                 "=" * (width + 30),
                 f"{'test':<{width}} {'wall (s)':>10} {'peak RSS (MB)':>15}",
                 "-" * (width + 30)]
        for nodeid, seconds, rss in shown:
            flag = ("  OVER 10 MIN" if seconds >= HARD_LIMIT_S else
                    "  OVER LIMIT" if seconds > limit_for(nodeid) else "")
            name = nodeid if len(nodeid) <= width else "..." + nodeid[-(width - 3):]
            lines.append(f"{name:<{width}} {seconds:>10.2f} "
                         f"{rss / 1e6:>15.1f}{flag}")
        lines.append("-" * (width + 30))
        peak_gb = self.peak_rss / 1e9
        slowest = max((s for _n, s, _r in self.records), default=0.0)
        lines.append(f"tests: {len(self.records)}   slowest test: {slowest:.2f} s "
                     f"(limit {TEST_LIMIT_S:.0f} s, {HEAVY_TEST_LIMIT_S:.0f} s for HSE06, "
                     f"spin-orbit, supercell, large-system and embedding tests, "
                     f"{PAW_DATASET_TEST_LIMIT_S:.0f} s for PAW datasets)")
        lines.append(f"session wall time: {total:.2f} s (limit "
                     f"{SESSION_LIMIT_S:.0f} s)")
        rss_limit = rss_limit_gb(n for n, _s, _r in self.records)
        lines.append(f"peak RSS: {peak_gb:.3f} GB (limit {rss_limit:.0f} GB)")
        breaches = []
        if slowest >= HARD_LIMIT_S:
            breaches.append(f"a test reached the {HARD_LIMIT_S:.0f} s rule "
                            "(the session fails)")
        elif any(s > limit_for(n) for n, s, _r in self.records):
            breaches.append("a test exceeded the per-test limit")
        if total > SESSION_LIMIT_S:
            breaches.append("the session exceeded its limit")
        if peak_gb > rss_limit:
            breaches.append("peak RSS exceeded its limit")
        lines.append("limits: " + ("RESPECTED" if not breaches
                                   else "BREACHED -- " + "; ".join(breaches)))
        lines.append("")
        return "\n".join(lines)


_LOG = ResourceLog()


@pytest.fixture(scope="session", autouse=True)
def resource_report():
    """Session-wide resource log; prints and writes the summary at teardown."""
    _LOG.session_start = _now()
    yield _LOG
    _LOG.finish()
    text = _LOG.table()
    try:
        with open(REPORT_PATH, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError:
        pass
    # Shown with ``pytest -s``; the terminal summary below shows it always.
    print(_LOG.table(TERMINAL_ROWS))


class TimeLimitExceeded(BaseException):
    """A test ran into the 10-minute rule (:data:`HARD_LIMIT_S`).

    A ``BaseException`` so a test's own ``except Exception`` cannot swallow it;
    pytest reports it as that test's failure.
    """


#: Start of the test now running, shared by its three stage timers.
_TEST_START = {"t": 0.0}


@contextlib.contextmanager
def _ceiling(item, stage):
    """Arm the 10-minute timer for what is left of ``item``'s budget.

    ``SIGALRM`` raises :class:`TimeLimitExceeded` in the test; a watchdog ends
    the process if the test is inside native code that never returns to Python
    (the handler could not run).  Where the signal does not exist (Windows) or
    this is not the main thread, nothing is armed; the measured wall time still
    sets the exit status.
    """
    if not hasattr(signal, "setitimer") or \
            threading.current_thread() is not threading.main_thread():
        yield
        return
    remaining = max(HARD_LIMIT_S - (_now() - _TEST_START["t"]), 0.001)

    def expired(_signum, _frame):
        raise TimeLimitExceeded(
            f"{item.nodeid} reached the 10-minute rule ({HARD_LIMIT_S:.0f} s) "
            f"during {stage}: shrink the test or delete it")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    faulthandler.dump_traceback_later(remaining + WATCHDOG_GRACE_S, exit=True)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGALRM, previous)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Time the whole protocol (setup + call + teardown) of one test."""
    start = _now()
    _TEST_START["t"] = start
    yield
    _LOG.add(item.nodeid, _now() - start)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    with _ceiling(item, "setup"):
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    with _ceiling(item, "the test call"):
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    with _ceiling(item, "teardown"):
        yield


def pytest_sessionfinish(session, exitstatus):
    """A test that took 10 minutes or more fails the session, even if it passed."""
    if any(seconds >= HARD_LIMIT_S for _n, seconds, _r in _LOG.records) \
            and exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _LOG.records:
        return
    if _LOG.session_wall is None:
        _LOG.finish()
    for line in _LOG.table(TERMINAL_ROWS).splitlines():
        terminalreporter.write_line(line)


class H2Hamiltonian(NamedTuple):
    """A saved H2 qubit Hamiltonian and the energy of the run that wrote it."""

    path: Path
    energy_ev: float
    energy_hartree: float


@pytest.fixture(scope="session")
def h2_hamiltonian(tmp_path_factory):
    """H2 in a 5 A box (NAO SZ): its Hamiltonian file and energy.

    One public-API run (``Mandacaru(method="adapt-vqe", save_hamiltonian=...)``)
    builds the file the quantum-method tests load; its reported energy is the
    number those tests hold the loaded runs to.
    """
    import numpy as np

    from mandacaru import Geometry, Mandacaru

    path = tmp_path_factory.mktemp("h2") / "h2_hamiltonian.parquet"
    geometry = Geometry((1, 1), np.array([[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]]),
                        np.eye(3) * 5)
    with Mandacaru(method="adapt-vqe", basis={"name": "NAO", "size": "SZ"}, trace=False,
                   max_iterations=1, save_hamiltonian=path,
                   parallelization={"threads": 1}) as calc:
        result = calc.run(geometry)
        return H2Hamiltonian(path, result.optimal_energy, result.energy_hartree)


def pytest_sessionstart(session):
    """Name the pseudopotential library variables that are unset or wrong.

    The PAW-LCAO datasets live outside the package, so
    every test that loads one fails with a ``LibraryPathError`` without its
    variable; this says why once, at the top, instead of in each traceback.
    (A report header would be hidden by the ``-q`` in ``addopts``.)
    """
    from mandacaru.pseudopotentials.environment import (FAMILY_VARIABLES,
                                                        LibraryPathError,
                                                        repository_path)
    missing = []
    for family, variable in FAMILY_VARIABLES.items():
        try:
            repository_path(family)
        except LibraryPathError:
            missing.append(variable)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if missing and reporter is not None:
        reporter.write_line(
            f"pseudopotential libraries: {', '.join(missing)} unset or not a "
            "folder -- tests that load those datasets will fail "
            "(mandacaru-paw --status)", yellow=True)
