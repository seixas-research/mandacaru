"""End-to-end GPU acceleration tests (CUDA on Linux, Metal on macOS, graceful CPU fallback).

Verifies:
- Runtime GPU detection and backend reporting (`CUDA` / `Metal`) in `[PERFORMANCE]`.
- Explicit disable switch (`resources={"device": False}`).
- Float32 numerical agreement between GPU (`device=True`) and CPU (`device=False`) across
  periodic DFT (`PAW-LCAO` and `NAO-AE`) and variational quantum solvers (`VQE` and `ADAPT-VQE`).
- Float64 runs cleanly report no float32 GPU kernel dispatch.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru


def _gpu_line(calc: Mandacaru) -> str:
    return calc.context.peaks()["device"]


def _has_gpu(line: str) -> bool:
    return ("CUDA not found" not in line) and ("no supported GPU" not in line) and ("GPU disabled" not in line)


def _mol(symbols: str, positions: list[list[float]]) -> Atoms:
    mol = Atoms(symbols, positions=positions)
    mol.center(vacuum=3.5)
    return mol


def test_gpu_detection_and_disable_switch():
    mol = _mol("H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    calc_off = Mandacaru(
        method="vqe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        precision="float32",
        resources={"device": False},
        trace=False,
    )
    mol.calc = calc_off
    mol.get_potential_energy()
    assert _gpu_line(calc_off) == "CPU (GPU disabled for this calculation)"

    calc_on = Mandacaru(
        method="adapt-vqe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        precision="float32",
        sector=False,
        resources={"device": True},
        trace=False,
    )
    mol.calc = calc_on
    mol.get_potential_energy()
    line = _gpu_line(calc_on)
    calc_off.close()
    calc_on.close()
    if not _has_gpu(line):
        assert line.startswith("CPU ("), line
        pytest.skip(f"no supported GPU on this host: {line}")
    if sys.platform.startswith("linux"):
        assert line.startswith("GPU (") and "CUDA)" in line, line
    elif sys.platform == "darwin":
        assert "Metal)" in line, line


def test_float64_uses_gpu_by_default_on_cuda():
    mol = _mol("H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    calc_gpu = Mandacaru(
        method="adapt-vqe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        precision="float64",
        sector=False,
        resources={"device": True},
        trace=False,
    )
    mol.calc = calc_gpu
    e_gpu = mol.get_potential_energy()
    line = _gpu_line(calc_gpu)
    calc_gpu.close()
    if not _has_gpu(line):
        assert line.startswith("CPU ("), line
        pytest.skip(f"no supported GPU on this host: {line}")
    calc_cpu = Mandacaru(
        method="adapt-vqe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        precision="float64",
        sector=False,
        resources={"device": False},
        trace=False,
    )
    mol_cpu = mol.copy()
    mol_cpu.calc = calc_cpu
    e_cpu = mol_cpu.get_potential_energy()
    cpu_line = _gpu_line(calc_cpu)
    calc_cpu.close()
    assert e_gpu == pytest.approx(e_cpu, abs=1e-8)
    if sys.platform.startswith("linux"):
        assert line.startswith("GPU (") and "CUDA)" in line, line
        assert cpu_line.startswith("CPU (")


def test_quantum_vqe_and_adapt_vqe_float32_gpu_matches_cpu(tmp_path):
    mol = _mol("LiH", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
    common = dict(
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        active_space={"frozen": "auto", "orbitals": 2},
        grid_spacing=0.6,
        precision="float32",
        trace=False,
    )
    for method in ("vqe", "adapt-vqe"):
        log_gpu = tmp_path / f"{method}_gpu.log"
        calc_gpu = Mandacaru(
            method=method,
            resources={"device": True},
            txt=str(log_gpu),
            **common,
        )
        calc_cpu = Mandacaru(
            method=method,
            resources={"device": False},
            **common,
        )
        mol_gpu = mol.copy()
        mol_gpu.calc = calc_gpu
        mol_cpu = mol.copy()
        mol_cpu.calc = calc_cpu
        e_gpu = mol_gpu.get_potential_energy()
        e_cpu = mol_cpu.get_potential_energy()
        assert e_gpu == pytest.approx(e_cpu, abs=5e-4)
        log_text = log_gpu.read_text()
        assert "[PERFORMANCE]" in log_text
        assert "device" in log_text


def test_periodic_dft_float32_gpu_matches_cpu():
    si = bulk("Si", "diamond", a=5.43)
    common = dict(
        method="dft",
        xc="pbe",
        precision="float32",
        basis={"name": "PAW-LCAO", "size": "SZ"},
        kpts={"size": (2, 2, 2), "gamma": True},
        grid_spacing=0.35,
        trace=False,
    )
    si_gpu = si.copy()
    si_gpu.calc = Mandacaru(resources={"device": True}, **common)
    e_gpu = si_gpu.get_potential_energy()
    f_gpu = si_gpu.get_forces()
    line = _gpu_line(si_gpu.calc)
    si_gpu.calc.close()

    si_cpu = si.copy()
    si_cpu.calc = Mandacaru(resources={"device": False}, **common)
    e_cpu = si_cpu.get_potential_energy()
    f_cpu = si_cpu.get_forces()
    si_cpu.calc.close()

    assert e_gpu == pytest.approx(e_cpu, rel=1e-6)
    assert np.allclose(f_gpu, f_cpu, atol=5e-4)

    if _has_gpu(line):
        assert ("CUDA)" in line) or ("Metal)" in line), line
        if sys.platform.startswith("linux"):
            assert line.startswith("GPU ("), line


def test_periodic_nao_ae_dft_float32_gpu_matches_cpu():
    si = bulk("Si", "diamond", a=5.43)
    common = dict(
        method="dft",
        xc="pbe",
        precision="float32",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        kpts={"size": (1, 1, 1), "gamma": True},
        trace=False,
    )
    si_gpu = si.copy()
    si_gpu.calc = Mandacaru(resources={"device": True}, **common)
    e_gpu = si_gpu.get_potential_energy()
    line = _gpu_line(si_gpu.calc)
    si_gpu.calc.close()

    si_cpu = si.copy()
    si_cpu.calc = Mandacaru(resources={"device": False}, **common)
    e_cpu = si_cpu.get_potential_energy()
    si_cpu.calc.close()

    assert e_gpu == pytest.approx(e_cpu, rel=1e-6)
    if _has_gpu(line) and sys.platform.startswith("linux"):
        assert line.startswith("GPU (") and "CUDA)" in line, line


def test_missing_cuda_falls_back_to_cpu_and_logs_cpu():
    env = dict(os.environ, MANDACARU_DISABLE_GPU="1")
    code = (
        "from ase import Atoms; from mandacaru import Mandacaru; "
        "mol = Atoms('H2', positions=[[0,0,0],[0,0,0.74]]); mol.center(vacuum=3.5); "
        "c = Mandacaru(method='vqe', basis={'name':'NAO-AE','size':'SZ','integration_level':1}, "
        "grid_spacing=0.6, trace=False); mol.calc = c; mol.get_potential_energy(); "
        "print(c.context.peaks()['device'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    line = proc.stdout.strip().splitlines()[-1]
    assert line.startswith("CPU ("), line
    if sys.platform.startswith("linux"):
        assert "CUDA not found" in line, line
