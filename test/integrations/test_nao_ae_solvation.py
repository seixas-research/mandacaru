"""Integration tests for NAO-AE implicit continuum solvation (molecular and periodic)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "SZ", "integration_level": 0}


def _water_molecule():
    return Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])


def _water_periodic():
    atoms = Atoms(
        "H2O",
        positions=[[2.6, 2.6, 2.6], [2.6, 3.357, 3.186], [2.6, 1.843, 3.186]],
        cell=[5.3, 5.3, 5.3],
        pbc=True,
    )
    return atoms


def test_nao_ae_molecular_implicit_solvation_and_log(tmp_path):
    log_path = tmp_path / "water_solv.txt"
    vac = _water_molecule()
    vac.calc = Mandacaru(method="dft", xc="pbe", basis=BASIS, scf_options={"guesses": 1}, trace=False)
    e_vac = vac.get_potential_energy()
    assert vac.calc.result.solvation is None
    vac.calc.close()

    solv = _water_molecule()
    solv.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis=BASIS,
        solvent="water",
        scf_options={"guesses": 1},
        txt=str(log_path),
        trace=False,
    )
    e_solv = solv.get_potential_energy()
    s = solv.calc.result.solvation
    assert s is not None
    assert s.solvent == "water"
    assert s.electrostatic < 0.0
    assert s.cavitation > 0.0
    assert e_solv < e_vac
    forces = solv.get_forces()
    assert forces.shape == (3, 3) and np.all(np.isfinite(forces))
    text = log_path.read_text()
    assert "[IMPLICIT SOLVATION]" in text
    assert "gpe_iterations:" in text
    solv.calc.close()


def test_nao_ae_periodic_implicit_solvation_and_electrolyte(tmp_path):
    log_path = tmp_path / "crystal_solv.txt"
    vac = _water_periodic()
    vac.calc = Mandacaru(
        method="dft", xc="pbe", basis=BASIS, kpts={"size": (1, 1, 1), "gamma": True}, trace=False,
    )
    e_vac = vac.get_potential_energy()
    vac.calc.close()

    solv = _water_periodic()
    solv.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis=BASIS,
        kpts={"size": (1, 1, 1), "gamma": True},
        solvent="water",
        electrolyte_conc=0.5,
        pb_mode="linear",
        txt=str(log_path),
        trace=False,
    )
    e_solv = solv.get_potential_energy()
    s = solv.calc.result.solvation
    assert s is not None
    assert s.solvent == "water"
    assert s.electrostatic < 0.0
    assert e_solv < e_vac
    forces = solv.get_forces()
    assert forces.shape == (3, 3) and np.all(np.isfinite(forces))
    assert "[IMPLICIT SOLVATION]" in log_path.read_text()
    solv.calc.close()


def test_molecular_non_nao_ae_refuses_solvent_cleanly():
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6], pbc=False)
    h2.calc = Mandacaru(
        method="dft", xc="lda", basis="sto-3g", grid_spacing=0.4, solvent="water", trace=False,
    )
    with pytest.raises(NotImplementedError, match="NAO-AE"):
        h2.get_potential_energy()
    h2.calc.close()
