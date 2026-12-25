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


def test_manby_miller_and_spade_on_nao_ae_crystal():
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
