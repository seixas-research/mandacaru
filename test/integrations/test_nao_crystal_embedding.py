"""Projection-based embedding of a ``NAO`` crystal at Gamma: with every atom active the active subsystem is
the whole crystal, and with the Hartree-Fock functional as the environment the embedded energy is the
Hartree-Fock energy of the whole crystal (the Huzinaga projector is exact there)."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "SZ", "integration_level": 0}
BOHR = 0.529177210903


def crystal(symbol, z1, z2, **options):
    atoms = Atoms(symbol * 2, positions=[[1.6, 1.6, z1 * BOHR], [1.6, 1.6, z2 * BOHR]], cell=[3.2, 3.2, 11 * BOHR], pbc=True)
    method = options.pop("method")
    atoms.calc = Mandacaru(method=method, grid_spacing=0.3, basis=BASIS, kpts=(1, 1, 1), **options)
    return atoms


def test_embedding_with_every_atom_active_equals_the_plain_quantum_run():
    plain = crystal("H", 2.5, 4.0, method="vqe").get_potential_energy()
    embedded = crystal("H", 2.5, 4.0, method="vqe", embedding={"active_atoms": [0, 1]})
    assert abs(embedded.get_potential_energy() - plain) < 1e-4
    assert embedded.calc.result._raw["embedding"]["environment_orbitals"] == 0


@pytest.fixture(scope="module")
def embedded64():
    atoms = crystal("He", 2.5, 8.5, method="vqe", embedding={"active_atoms": [0], "xc": "hf"})
    atoms.get_potential_energy()
    return atoms


def test_a_hartree_fock_environment_returns_the_hartree_fock_energy_of_the_crystal(embedded64):
    whole = crystal("He", 2.5, 8.5, method="rhf").get_potential_energy()
    embedded = embedded64
    # With strict Pauli complement-subspace projection, SZ He2 (2 orbitals, 4 electrons) projects
    # out the 1 frozen environment orbital leaving 1 active orbital with 2 electrons (exact HF-in-HF).
    assert abs(whole - embedded.get_potential_energy()) < 1e-6
    assert embedded.calc.result._raw["embedding"]["environment_orbitals"] == 1
    assert embedded.calc.result._raw["embedding"]["space_orbitals"] == 1


def test_the_float32_embedding_follows_the_float64_one(embedded64):
    wide = embedded64.get_potential_energy()
    narrow = crystal("He", 2.5, 8.5, method="vqe", embedding={"active_atoms": [0], "xc": "hf"}, precision="float32")
    assert abs(narrow.get_potential_energy() - wide) < 2e-2
    assert narrow.calc.result._raw["embedding"]["environment_orbitals"] == 1


def test_manby_miller_and_spade_on_nao_crystal():
    huz = crystal(
        "He", 2.5, 8.5, method="vqe",
        embedding={"active_atoms": [0], "xc": "lda", "localization": "spade", "projector": "huzinaga"},
    )
    mm = crystal(
        "He", 2.5, 8.5, method="vqe",
        embedding={
            "active_atoms": [0], "xc": "lda", "localization": "spade",
            "projector": "manby-miller", "level_shift": 1e6,
        },
    )
    e_huz = huz.get_potential_energy()
    e_mm = mm.get_potential_energy()
    assert abs(e_huz - e_mm) < 1e-4
    diag_huz = huz.calc.result.embedding
    diag_mm = mm.calc.result.embedding
    assert diag_huz["projector"] == "huzinaga"
    assert diag_mm["projector"] == "manby-miller"
    assert diag_mm["level_shift"] == 1e6
    assert diag_huz["embedded_scf_converged"] is True
    assert diag_mm["embedded_scf_converged"] is True
    assert diag_huz["projector_residual"] < 1e-7
    assert diag_mm["projector_residual"] < 1e-4
    # Complement space projected out the 1 environment orbital (2 SZ orbitals -> 1 active orbital)
    assert diag_huz["space_orbitals"] == 1
    assert diag_mm["space_orbitals"] == 1
    huz.calc.close()
    mm.calc.close()


def stretched_in_helium(precision="float64", two_body=None, hubbard_u=None, solvent=None, **embedding):
    """A hydrogen molecule stretched to 1.1 Angstrom and a helium atom in a small cell; by default
    the molecule is the active subsystem."""
    atoms = Atoms("H2He", positions=[[1.3, 1.3, 0.4], [1.3, 1.3, 1.5], [1.3, 1.3, 2.85]],
                  cell=[2.6, 2.6, 3.8], pbc=True)
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.6, basis={**BASIS, "points": 30}, kpts=(1, 1, 1),
                           precision=precision, trace=False, two_body=two_body, hubbard_u=hubbard_u, solvent=solvent,
                           embedding={"active_atoms": [0, 1], "xc": "lda", **embedding})
    return atoms


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_the_solvated_force_of_an_embedded_crystal_pulls_a_stretched_pair_together(precision):
    """Water lowers the embedded energy of this crowded cell (by little: the solvent barely
    enters it), and the stretched molecule is still pulled together by a force that does not push
    the whole cell."""
    vacuum = stretched_in_helium(precision).get_potential_energy()
    atoms = stretched_in_helium(precision, solvent="water")
    assert vacuum - atoms.get_potential_energy() > 2e-4
    forces = atoms.get_forces()
    assert forces[0, 2] > 0.5 and forces[1, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < (5e-2 if precision == "float64" else 1e-1)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_hubbard_u_on_the_environment_of_an_embedded_crystal(precision):
    """The stretched hydrogen molecule is the environment (helium is active): U on its 1s shells
    raises the energy, and its atoms are still pulled together."""
    options = dict(precision=precision, active_atoms=[2])
    plain = stretched_in_helium(**options).get_potential_energy()
    atoms = stretched_in_helium(hubbard_u={"H": {"l": "s", "U": 4.0}}, **options)
    assert atoms.get_potential_energy() > plain + 0.1
    forces = atoms.get_forces()
    assert atoms.calc.result.embedding["environment_orbitals"] == 1
    assert forces[0, 2] > 0.5 and forces[1, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < (1e-3 if precision == "float64" else 5e-2)


@pytest.mark.parametrize(("localization", "precision", "fit"),
                         [("pipek-mezey", "float64", None), ("spade", "float32", "ri-v"),
                          ("pipek-mezey", "float64", "ri-lvl")])
def test_the_force_of_an_embedded_crystal_pushes_a_compressed_pair_apart(localization, precision, fit):
    atoms = Atoms("He2", positions=[[1.3, 1.3, 1.0], [1.3, 1.3, 2.3]], cell=[2.6, 2.6, 4.2], pbc=True)
    two_body = {"method": fit, "extra": [[0, 1.0], [1, 1.0]]} if fit else None
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.6, kpts=(1, 1, 1), precision=precision, trace=False,
                           basis={**BASIS, "points": 30, "onset": 2.5, "width": 1.5}, two_body=two_body,
                           embedding={"active_atoms": [0], "xc": "lda", "localization": localization})
    forces = atoms.get_forces()
    assert atoms.calc.result.embedding["environment_orbitals"] == 1
    assert forces[0, 2] < -0.5 and forces[1, 2] > 0.5
    assert np.abs(forces.sum(axis=0)).max() < (1e-3 if precision == "float64" else 5e-2)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_the_local_fit_keeps_the_energy_of_a_semilocal_environment(precision):
    """The local fit of the Coulomb term is a small error of the integrals, also when the
    environment functional has no exact exchange."""
    fitted = stretched_in_helium(precision, two_body={"method": "ri-lvl", "extra": [[0, 1.0], [1, 1.0]]})
    exact = stretched_in_helium(precision).get_potential_energy()
    assert abs(fitted.get_potential_energy() - exact) < 0.05


@pytest.mark.parametrize(("fit", "precision"), [("ri-v", "float64"), ("ri-lvl", "float32")])
def test_a_fitted_embedding_with_every_atom_active_equals_the_plain_fitted_run(fit, precision):
    options = dict(method="vqe", precision=precision,
                   two_body={"method": fit, "extra": [[0, 1.0], [0, 2.0], [1, 1.0], [2, 2.0]]})
    plain = crystal("H", 2.5, 4.0, **options).get_potential_energy()
    atoms = crystal("H", 2.5, 4.0, embedding={"active_atoms": [0, 1]}, **options)
    assert abs(atoms.get_potential_energy() - plain) < (1e-4 if precision == "float64" else 2e-2)
    assert atoms.calc.result._raw["embedding"]["environment_orbitals"] == 0


SCALAR = {**BASIS, "relativity": "scalar"}
SPIN_ORBIT = {**SCALAR, "spin_orbit": True}


def stretched_spin_orbit(basis=SPIN_ORBIT, **embedding):
    atoms = stretched_in_helium(**embedding)
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.6, basis={**basis, "points": 30}, kpts=(1, 1, 1),
                           trace=False, embedding={"active_atoms": [0, 1], "xc": "lda", **embedding})
    return atoms


@pytest.mark.parametrize("localization", ["pipek-mezey", "spade"])
def test_a_spin_orbit_embedding_without_spin_orbit_strength_is_the_collinear_one(localization):
    """Hydrogen and helium have only s functions: the spinor embedding partitions Kramers pairs and
    gives the restricted embedded energy."""
    energies = [stretched_spin_orbit(basis, localization=localization).get_potential_energy()
                for basis in (SPIN_ORBIT, SCALAR)]
    assert abs(energies[0] - energies[1]) < 1e-6


@pytest.mark.parametrize("localization", ["pipek-mezey", "spade"])
def test_the_force_of_an_embedded_spin_orbit_crystal_pushes_a_compressed_pair_apart(localization):
    atoms = Atoms("He2", positions=[[1.3, 1.3, 1.0], [1.3, 1.3, 2.3]], cell=[2.6, 2.6, 4.2], pbc=True)
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.6, kpts=(1, 1, 1), trace=False,
                           basis={**SPIN_ORBIT, "points": 30, "onset": 2.5, "width": 1.5},
                           embedding={"active_atoms": [0], "xc": "lda", "localization": localization})
    forces = atoms.get_forces()
    assert atoms.calc.result.embedding["environment_orbitals"] == 1
    assert forces[0, 2] < -0.5 and forces[1, 2] > 0.5
    assert np.abs(forces.sum(axis=0)).max() < 1e-3
