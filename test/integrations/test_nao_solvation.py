"""Integration tests for NAO implicit continuum solvation (molecular and periodic)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "SZ", "integration_level": 0}


def _water_molecule():
    return Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])


def _water_periodic():
    atoms = Atoms(
        "OH2",
        positions=[[2.6, 2.6, 2.6], [2.6, 3.357, 3.186], [2.6, 1.843, 3.186]],
        cell=[5.3, 5.3, 5.3],
        pbc=True,
    )
    return atoms


def test_nao_molecular_implicit_solvation_and_log(tmp_path):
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


def test_nao_periodic_implicit_solvation_and_electrolyte(tmp_path):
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
    written = log_path.read_text()
    assert "[IMPLICIT SOLVATION]" in written
    assert "box_grid: " in written and "coarser than" not in written
    solv.calc.close()


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_solvated_variational_state_of_a_stretched_molecule_pulls_its_atoms_together(precision):
    energies = {}
    for method in ("rhf", "vqe"):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        atoms.calc = Mandacaru(method=method, basis=BASIS, solvent="water", precision=precision, trace=False)
        energies[method] = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert forces[0][2] > 0.5 and forces[1][2] < -0.5
        assert np.abs(forces.sum(axis=0)).max() < 0.1
        atoms.calc.close()
    # The variational state of the reference's solvated Hamiltonian lies below the reference.
    assert energies["vqe"] < energies["rhf"] - 0.1


def _solvated_h2_crystal(method, precision="float64"):
    atoms = Atoms("H2", positions=[[1.5, 1.5, 1.2], [1.5, 1.5, 2.7]], cell=[3.0, 3.0, 4.0], pbc=True)
    atoms.calc = Mandacaru(
        method=method, basis=BASIS, grid_spacing=0.6, kpts=(1, 1, 1), solvent="water",
        precision=precision, trace=False,
    )
    return atoms


def test_solvated_variational_state_of_a_crystal_restores_a_stretched_bond():
    energies = {}
    for method in ("rhf", "vqe"):
        atoms = _solvated_h2_crystal(method)
        energies[method] = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert forces[0][2] > 0.5 and forces[1][2] < -0.5
        assert np.abs(forces.sum(axis=0)).max() < 0.1
        atoms.calc.close()
    assert energies["vqe"] < energies["rhf"]


def test_solvated_variational_crystal_refuses_float32():
    atoms = _solvated_h2_crystal("vqe", precision="float32")
    with pytest.raises(ValueError, match="float64 only"):
        atoms.get_potential_energy()
    atoms.calc.close()


def test_solvated_spinor_force_of_a_closed_shell_molecule_equals_the_closed_shell_force():
    # A singlet solved with spinors is the same state, so the solvent pulls on it the same way.
    forces = []
    for spinor in (False, True):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        if spinor:
            atoms.set_initial_magnetic_moments(np.zeros((2, 3)))
        atoms.calc = Mandacaru(method="dft", xc="pbe", basis=BASIS, solvent="water", trace=False)
        atoms.get_potential_energy()
        forces.append(atoms.get_forces())
        atoms.calc.close()
    assert np.abs(forces[1] - forces[0]).max() < 1e-3
    assert forces[0][0][2] > 0.5 and forces[0][1][2] < -0.5


def test_solvated_spinor_excited_force_of_a_singlet_equals_the_closed_shell_force():
    # The singlet is the first root of a closed shell and the fourth of spinors (after the
    # three components of the triplet).
    energies, forces = [], []
    for spinor, root in ((False, 0), (True, 3)):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        if spinor:
            atoms.set_initial_magnetic_moments(np.zeros((2, 3)))
        atoms.calc = Mandacaru(
            method="dft", xc="pbe", basis=BASIS, solvent="water",
            excited_state={"root": root, "track": "overlap"}, trace=False,
        )
        energies.append(atoms.get_potential_energy())
        forces.append(atoms.get_forces())
        assert atoms.calc.result.solvation is not None
        atoms.calc.close()
    assert abs(energies[1] - energies[0]) < 1e-5
    assert np.abs(forces[1] - forces[0]).max() < 1e-3
    assert np.abs(forces[0].sum(axis=0)).max() < 0.1


def test_generalized_hartree_fock_of_a_closed_shell_molecule_in_water_is_the_restricted_one():
    energies, forces = [], []
    for method in ("rhf", "ghf"):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        atoms.calc = Mandacaru(method=method, basis=BASIS, solvent="water", trace=False)
        energies.append(atoms.get_potential_energy())
        forces.append(atoms.get_forces())
        atoms.calc.close()
    dry = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    dry.calc = Mandacaru(method="ghf", basis=BASIS, trace=False)
    assert abs(energies[1] - dry.get_potential_energy()) > 5e-3
    dry.calc.close()
    assert abs(energies[1] - energies[0]) < 1e-5
    assert np.abs(forces[1] - forces[0]).max() < 1e-3
    assert forces[1][0][2] > 0.5 and forces[1][1][2] < -0.5


def test_molecular_non_nao_refuses_solvent_cleanly():
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6], pbc=False)
    h2.calc = Mandacaru(
        method="dft", xc="lda", basis="sto-3g", grid_spacing=0.4, solvent="water", trace=False,
    )
    with pytest.raises(NotImplementedError, match="NAO"):
        h2.get_potential_energy()
    h2.calc.close()


def test_solvent_box_at_its_point_cap_warns():
    """Two hydrogen molecules 9 A apart need more than 64 points at 0.40 Bohr along z."""
    atoms = Atoms("H4", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.9], [0.0, 0.0, 9.0], [0.0, 0.0, 9.9]])
    atoms.calc = Mandacaru(method="dft", xc="pbe", basis=BASIS, solvent="water", trace=False)
    atoms.get_potential_energy()
    assert "x 64 points" in atoms.calc.result.solvation.txt
    assert "coarser than 0.40 Bohr" in atoms.calc.result.solvation.txt
    atoms.calc.close()
