"""Both precisions on both routes: ``resources={"device": True}`` and ``False``.

Each case (a NAO-AE molecule, a NAO-AE crystal, a PAW-LCAO molecule and an
ADAPT-VQE state vector) runs at float64 and float32 on both routes. The two
agree within the tolerance of the precision, and the ``device`` line of
``[PERFORMANCE]`` names the route: the GPU for ``device=True`` on a CUDA
machine, the host for ``device=False``. Without a CUDA device the host route is
asserted instead.

Tolerances. float64: 1e-10 Ha and 1e-10 Ha/Bohr (stress: 1e-10 Ha/Bohr^3).
float32: ``k = 256 eps32 |E|`` with ``eps32 = 2^-23``, about 1e-3 eV for the
30 eV cells here; forces ``k`` per angstrom, stress ``k`` per cell volume.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Hartree

from mandacaru import Mandacaru

NAO = {"name": "NAO-AE", "size": "SZ", "integration_level": 0}


def _h2() -> Atoms:
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.05, 0.02, 0.80]])
    mol.center(vacuum=3.5)
    return mol


def _lih() -> Atoms:
    mol = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.05, 0.02, 1.6]])
    mol.center(vacuum=3.5)
    return mol


def _crystal() -> Atoms:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.05, 0.02, 0.80]], cell=[3.5] * 3,
                  pbc=True)
    atoms.center()
    return atoms


#: case -> (structure, calculator options, quantities, device kernels that must run)
CASES = {
    "nao_ae_molecule": (_h2, dict(method="dft", xc="lda", basis=NAO),
                        "EF", ("matrix products",)),
    "nao_ae_crystal": (_crystal, dict(method="dft", xc="lda", basis=NAO,
                                      grid_spacing=0.4, kpts=(2, 1, 1)),
                       "EFS", ("matrix products",)),
    "paw_lcao_molecule": (_h2, dict(method="dft", xc="lda",
                                    basis={"name": "PAW-LCAO", "size": "SZ"},
                                    grid_spacing=0.3),
                          "EF", ("matrix products",)),
    "adapt_vqe_state_vector": (_lih, dict(method="adapt-vqe", basis=NAO,
                                          grid_spacing=0.6, sector=False,
                                          active_space={"frozen": "auto",
                                                        "orbitals": 2}),
                               "EF", ("matrix products", "rotations", "overlaps")),
}
DISABLED = "CPU (GPU disabled for this calculation)"


def _run(case: str, precision: str, device: bool, txt=None):
    build, options, wanted, _ = CASES[case]
    atoms = build()
    with Mandacaru(precision=precision, resources={"device": device},
                   trace=False, txt=txt, **options) as calc:
        atoms.calc = calc
        values = {"E": atoms.get_potential_energy()}
        if "F" in wanted:
            values["F"] = atoms.get_forces()
        if "S" in wanted:
            values["S"] = atoms.get_stress()
        line = calc.context.peaks()["device"]
    return atoms, values, line


def _tolerances(precision: str, energy: float, volume: float) -> dict:
    if precision == "float64":
        return {"E": 1e-10 * Hartree, "F": 1e-10 * Hartree / Bohr,
                "S": 1e-10 * Hartree / Bohr**3}
    k = 256 * float(np.finfo(np.float32).eps) * abs(energy)
    return {"E": k, "F": k, "S": k / volume}


def _device_count(line: str, kernel: str) -> int:
    counts = line.split(": ", 1)[1].split(" on the device", 1)[0]
    for part in counts.split(", "):
        number, name = part.split(" ", 1)
        if name == kernel:
            return int(number)
    raise AssertionError(f"no {kernel!r} in {line!r}")


def _cuda(line: str) -> bool:
    return sys.platform.startswith("linux") and "CUDA not found" not in line


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("case", list(CASES))
def test_both_routes_run_and_agree(case, precision, tmp_path):
    log = tmp_path / "run.log"
    atoms, on, line = _run(case, precision, True, txt=str(log))
    _, off, host_line = _run(case, precision, False)

    assert host_line == DISABLED
    tolerance = _tolerances(precision, off["E"], atoms.get_volume())
    for name in off:
        difference = np.max(np.abs(np.asarray(on[name]) - np.asarray(off[name])))
        assert difference <= tolerance[name], (name, difference, tolerance[name])

    performance = log.read_text().split("[PERFORMANCE]", 1)[1]
    assert line.split(":")[0] in performance
    if _cuda(line):
        assert line.startswith("GPU (") and "CUDA)" in line, line
        for kernel in CASES[case][3]:
            assert _device_count(line, kernel) > 0, line
    elif sys.platform.startswith("linux"):
        assert line.startswith("CPU (CUDA not found"), line
    else:
        assert line.startswith(("GPU (", "CPU (")), line


def _fresh(code: str, **env) -> str:
    """The standard output of ``code`` in a new process that has this module as ``t``."""
    load = (
        "import importlib.util, sys; "
        f"s = importlib.util.spec_from_file_location('t', {str(Path(__file__))!r}); "
        "t = importlib.util.module_from_spec(s); s.loader.exec_module(t); "
    )
    done = subprocess.run([sys.executable, "-c", load + code],
                          env=dict(os.environ, **env), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_device_false_never_opens_the_device(precision):
    if not sys.platform.startswith("linux"):
        assert _run("nao_ae_molecule", precision, False)[2] == DISABLED
        return
    # The CUDA libraries are loaded on the first use of the device: a process that
    # has run every case on the host has none of them mapped.
    _fresh(f"[t._run(case, {precision!r}, False) for case in t.CASES]; "
           "assert 'libcuda' not in open('/proc/self/maps').read()")


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_a_machine_without_a_gpu_runs_on_the_host(precision):
    out = _fresh(f"print(t._run('nao_ae_molecule', {precision!r}, True)[2])",
                 MANDACARU_DISABLE_GPU="1")
    line = out.strip().splitlines()[-1]
    if sys.platform.startswith("linux"):
        assert line.startswith("CPU (CUDA not found"), line
    elif sys.platform == "darwin":
        assert line.startswith(("GPU (", "CPU (")), line
    else:
        assert line.startswith("CPU ("), line
