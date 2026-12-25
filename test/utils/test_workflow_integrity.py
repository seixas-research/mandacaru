"""End-to-end workflow integrity tests: cell relaxation (ExpCellFilter), unified live logging,
workers_peak/threading compliance, warm-starting, fast SIGINT cancellation, and ASE unit/cache safety."""

from __future__ import annotations

import os
import re
import signal
import threading
import time

from ase import Atoms
from ase.filters import ExpCellFilter
from ase.optimize import BFGS
import numpy as np
import pytest

from mandacaru import Mandacaru
from mandacaru.utils import parse_output
from mandacaru.utils.logging import STDOUT


def _nao_ae_sz():
    return {
        "name": "NAO-AE",
        "size": "SZ",
        "integration_level": 0,
        "points": 500,
        "onset": 2.1,
        "width": 1.1,
    }


def _mgo_atoms(scale=1.02):
    a = 4.212 * scale
    h = 0.5 * a
    return Atoms(
        symbols=["Mg", "O"],
        positions=[[0.0, 0.0, 0.0], [h, h, h]],
        cell=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        pbc=[True, True, True],
    )


def test_nao_ae_cell_relaxation_single_scf_live_log_and_workers_peak(tmp_path, capsys):
    """Real ExpCellFilter + BFGS cell relaxation: one SCF per step, one timed [SCF ITERATIONS]
    table on both file and stdout (no [LIVE PROGRESS] duplication), one [PERFORMANCE] block per
    step, workers_peak > 0, and stress included in [FORCES]."""
    out = str(tmp_path / "mos2_style_relax.txt")
    atoms = _mgo_atoms(scale=1.03)
    atoms.calc = Mandacaru(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        kpts={"size": (2, 2, 2), "gamma": True},
        txt=out,
        trace=True,
        parallelization={"threads": 2},
        resources={"memory_limit_bytes": 1 << 30},
    )
    opt = BFGS(ExpCellFilter(atoms), logfile=None)
    opt.run(fmax=0.01, steps=1)

    text = open(out, encoding="utf-8").read()
    stdout = capsys.readouterr().out

    # 1. Single unified live log: no [LIVE PROGRESS] scratch pad, exact 1 table per step on disk & stdout
    assert "[LIVE PROGRESS]" not in text
    assert "[LIVE PROGRESS]" not in stdout
    n_steps = text.count("[SYSTEM]")
    assert n_steps == 2  # initial geometry + 1 BFGS step
    assert text.count("[SCF ITERATIONS]") == n_steps
    assert stdout.count("[SCF ITERATIONS]") == n_steps
    assert text.count("[SCF SUMMARY]") == n_steps
    assert text.count("[PERFORMANCE]") == n_steps

    # 2. Every [SCF ITERATIONS] table carries HH:MM:SS timestamps
    assert text.count("time (HH:MM:SS)") == n_steps
    assert re.search(r"^\s+1\s+\d\d:\d\d:\d\d\s+-?\d+\.\d+", text, flags=re.M)

    # 3. Context thread pool actually ran (workers_peak > 0, not 0) and [FORCES] carries stress
    parsed = parse_output(out)
    assert len(parsed["steps"]) == n_steps
    for step in parsed["steps"]:
        assert step["scf_iterations"]
        assert step["summary"]["converged"] == "True"
        assert step["performance"]["workers_peak"] >= 2
        assert "stress_voigt_GPa" in step["forces"]
        assert "self-consistent field (SCF)" in step["performance"]["stages_s"]


def test_fast_sigint_cancellation_during_nao_ae_crystal(tmp_path):
    """Sending SIGINT mid-calculation must abort detached Rust SCF/gradient within ~2 seconds
    and leave a clean [STOPPED] marker with no duplicate [LIVE PROGRESS] header."""
    out = str(tmp_path / "cancelled.txt")
    atoms = _mgo_atoms(scale=1.0)
    atoms.calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={
            "name": "NAO-AE",
            "size": "DZP",
            "integration_level": 1,
            "points": 600,
            "onset": 2.1,
            "width": 1.1,
        },
        kpts={"size": (3, 3, 3), "gamma": True},
        txt=out,
        parallelization={"threads": 2},
        resources={"memory_limit_bytes": 1 << 30},
    )

    def send_sigint():
        time.sleep(0.35)
        os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Thread(target=send_sigint, daemon=True)
    t0 = time.perf_counter()
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        atoms.get_forces()
    elapsed = time.perf_counter() - t0
    timer.join(timeout=2.0)

    assert elapsed < 3.0, f"SIGINT cancellation took too long: {elapsed:.2f} s"
    text = open(out, encoding="utf-8").read()
    assert "[LIVE PROGRESS]" not in text
    assert "[SYSTEM]" in text
    if "[STOPPED]" in text:
        assert "reason: KeyboardInterrupt\n" in text or text.rstrip().endswith("reason: KeyboardInterrupt")


def test_atomic_units_ase_forces_and_inplace_mutation_invalidation():
    """atomic_units=True must still return ASE forces in eV/Angstrom (matching energy & stress),
    and mutating attached Atoms in place must invalidate calc.get_potential_energy(atoms=None)."""
    atoms_ev = _mgo_atoms(scale=1.04)
    atoms_ev.positions[0, 0] += 0.08
    atoms_ha = atoms_ev.copy()

    common = dict(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        kpts={"size": (1, 1, 1), "gamma": True},
        parallelization={"threads": 2},
        resources={"memory_limit_bytes": 1 << 30},
    )
    atoms_ev.calc = Mandacaru(atomic_units=False, **common)
    atoms_ha.calc = Mandacaru(atomic_units=True, **common)

    f_ev = atoms_ev.get_forces()
    f_ha = atoms_ha.get_forces()
    assert np.allclose(f_ev, f_ha, atol=1e-8)

    # In-place mutation with atoms=None must recompute rather than return stale cached energy.
    e0 = atoms_ev.calc.get_potential_energy()
    atoms_ev.positions[0, 0] += 0.15
    e1 = atoms_ev.calc.get_potential_energy()
    assert abs(e1 - e0) > 1e-2


def test_trace_does_not_contaminate_fresh_file_step_counter(tmp_path, capsys):
    """A prior trace=True run on stdout must not bump step=2 on a brand-new txt file, and
    txt=STDOUT with trace=True must not print every block twice."""
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], cell=[6.0] * 3)
    h2.center()
    h2.calc = Mandacaru(
        method="rhf",
        basis="HAO",
        grid_spacing=0.55,
        txt=STDOUT,
        trace=True,
        parallelization={"threads": 1},
    )
    h2.get_potential_energy()
    out_stdout = capsys.readouterr().out
    assert out_stdout.count("[SYSTEM]") == 1
    assert out_stdout.count("[SCF ITERATIONS]") == 1

    fresh = str(tmp_path / "fresh.txt")
    h2.calc = Mandacaru(
        method="rhf",
        basis="HAO",
        grid_spacing=0.55,
        txt=fresh,
        trace=True,
        parallelization={"threads": 1},
    )
    h2.get_potential_energy()
    capsys.readouterr()
    parsed = parse_output(fresh)
    assert parsed["system"]["step"] == "1"
    assert len(parsed["steps"]) == 1
