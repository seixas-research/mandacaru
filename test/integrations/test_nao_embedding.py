"""Analytic forces of the projection-based embedded state of a molecule in the ``NAO`` basis."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

SZ = {"name": "NAO", "size": "SZ", "integration_level": 0}
SCALAR = {**SZ, "relativity": "scalar"}
SPIN_ORBIT = {**SCALAR, "spin_orbit": True}


def embedded(symbol, length, method="vqe", two_body=None, basis=SZ, **embedding):
    """``symbol``-H at ``length`` angstrom beside a helium atom, ``symbol``-H embedded."""
    atoms = Atoms([symbol, "H", "He"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, length], [2.1, 1.9, 0.9]])
    options = {"pool": "qeb"} if method == "adapt-vqe" else {}
    if two_body is not None:
        options["two_body"] = {"representation": "double-factorized", "truncation": two_body}
    atoms.calc = Mandacaru(method=method, basis=basis, trace=False, embedding={"active_atoms": [0, 1], **embedding},
                           optimizer={"method": "BFGS", "tol": 1e-8, "maxiter": 200}, **options)
    return atoms


@pytest.mark.parametrize("method, symbol, length, options", [
    ("vqe", "Li", 1.2, {}),
    ("adapt-vqe", "Li", 1.2, {"localization": "spade", "xc": "pbe"}),
    ("vqe", "Be", 1.0, {"reference": "uks"}),
])
def test_an_embedded_compressed_bond_is_pushed_apart(method, symbol, length, options):
    forces = embedded(symbol, length, method=method, **options).get_forces()
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_a_double_factorized_embedded_molecule_is_truncated_and_has_its_force():
    dense, truncated = embedded("Li", 1.2), embedded("Li", 1.2, two_body=2e-1)
    assert abs(truncated.get_potential_energy() - dense.get_potential_energy()) > 1e-4
    forces = truncated.get_forces()
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_a_double_factorized_unrestricted_embedding_warns_and_keeps_the_dense_tensor():
    dense = embedded("Be", 1.3, reference="uks").get_potential_energy()
    with pytest.warns(RuntimeWarning, match="spin-blocked"):
        energy = embedded("Be", 1.3, reference="uks", two_body=2e-1).get_potential_energy()
    assert energy == pytest.approx(dense, abs=1e-9)


@pytest.mark.parametrize("localization", ["pipek-mezey", "spade"])
def test_a_spin_orbit_embedded_molecule_without_spin_orbit_strength_is_the_collinear_one(localization):
    """Lithium, hydrogen and helium have only s functions here: the spinor embedding partitions
    Kramers pairs and gives the restricted embedded energy."""
    energies = [embedded("Li", 1.6, basis=basis, localization=localization).get_potential_energy()
                for basis in (SPIN_ORBIT, SCALAR)]
    assert abs(energies[0] - energies[1]) < 1e-6


@pytest.mark.parametrize("localization, symbol, length", [("pipek-mezey", "Li", 1.2), ("spade", "F", 0.7)])
def test_the_force_of_a_spin_orbit_embedded_molecule_pushes_a_compressed_bond_apart(localization, symbol, length):
    forces = embedded(symbol, length, basis=SPIN_ORBIT, localization=localization).get_forces()
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_a_spin_orbit_embedding_of_hydrogen_bromide_converges_its_localization():
    """The occupied spinors of bromine leave flat directions in the Pipek-Mezey functional (two
    orbitals of one atom); the localization ends where no rotation gains."""
    atoms = Atoms("HBrHe", positions=[[0.0, 0.0, 0.0], [0.15, 0.1, 1.45], [2.3, 1.9, 1.0]])
    atoms.calc = Mandacaru(method="vqe", basis=SPIN_ORBIT, trace=False,
                           embedding={"active_atoms": [0, 1], "xc": "lda", "frozen": 16, "active_orbitals": 3},
                           optimizer={"method": "BFGS", "tol": 1e-8, "maxiter": 200})
    atoms.get_potential_energy()
    assert atoms.calc.result.embedding["localization_converged"]


def test_a_double_factorized_spin_orbit_embedding_is_truncated_and_has_its_force():
    """Without truncation the model is the dense one; a truncated one differs and keeps a force."""
    dense = embedded("Li", 1.2, basis=SPIN_ORBIT).get_potential_energy()
    whole = embedded("Li", 1.2, basis=SPIN_ORBIT, two_body=0.0).get_potential_energy()
    assert whole == pytest.approx(dense, abs=1e-7)
    truncated = embedded("Li", 1.2, basis=SPIN_ORBIT, two_body=2e-1)
    assert abs(truncated.get_potential_energy() - dense) > 1e-4
    forces = truncated.get_forces()
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_a_spin_orbit_embedding_at_float32_is_refused_by_name():
    atoms = embedded("Li", 1.6, basis=SPIN_ORBIT)
    atoms.calc = Mandacaru(method="vqe", basis=SPIN_ORBIT, trace=False, precision="float32",
                           embedding={"active_atoms": [0, 1]})
    with pytest.raises(ValueError, match="spin-orbit"):
        atoms.get_potential_energy()


def test_an_embedded_restricted_open_shell_force_is_refused_by_name():
    atoms = embedded("Be", 1.3, reference="roks")
    atoms.get_potential_energy()
    with pytest.raises(NotImplementedError, match="restricted open-shell"):
        atoms.get_forces()
