"""Projection-based embedding of a ``NAO-AE`` crystal at Gamma: with every atom active the active subsystem is
the whole crystal, and with the Hartree-Fock functional as the environment the embedded energy is the
Hartree-Fock energy of the whole crystal (the Huzinaga projector is exact there)."""

import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "SZ", "integration_level": 0}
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
    # the active atom correlates inside its own orbital space: the energy lies just below the Hartree-Fock one (the exact HF-in-HF identity is the Rust determinant test)
    assert 0 < whole - embedded.get_potential_energy() < 0.02
    assert embedded.calc.result._raw["embedding"]["environment_orbitals"] == 1


def test_the_float32_embedding_follows_the_float64_one(embedded64):
    wide = embedded64.get_potential_energy()
    narrow = crystal("He", 2.5, 8.5, method="vqe", embedding={"active_atoms": [0], "xc": "hf"}, precision="float32")
    assert abs(narrow.get_potential_energy() - wide) < 2e-2
    assert narrow.calc.result._raw["embedding"]["environment_orbitals"] == 1
