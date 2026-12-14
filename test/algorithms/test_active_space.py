# -*- coding: utf-8 -*-
# file: test/algorithms/test_active_space.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""``active_space`` through ``Mandacaru(method="adapt-vqe")`` on a PAW-LCAO water.

The option must change the problem or be refused: never accepted and ignored. Minimal-basis
water has six spatial orbitals (four occupied, two virtual). The space of five keeps one
virtual orbital, the space of four keeps none (its energy is the reference's), and the
whole space keeps both, so the register, the Hamiltonian and the ADAPT-VQE energy all
differ and are ordered by the variational freedom each space has.
"""

from __future__ import annotations

import pytest
from ase.build import molecule

from mandacaru import Mandacaru

BASIS = {"name": "PAW-LCAO", "size": "SZ"}


def run(active_space, **options):
    atoms = molecule("H2O")
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="adapt-vqe", basis=BASIS, grid_spacing=0.35,
                           active_space=active_space, **options)
    energy = atoms.get_potential_energy()
    return atoms, energy


@pytest.fixture(scope="module")
def spaces():
    """Energy, qubits and Hamiltonian terms of the reference-only, one-virtual and whole spaces."""
    rows = {}
    for key, spec in (("reference", {"orbitals": 4}), ("one_virtual", {"orbitals": 5}), ("whole", None)):
        atoms, energy = run(spec)
        calc = atoms.calc
        rows[key] = (energy, calc.n_qubits, len(calc.result.qubit_hamiltonian().terms), atoms)
    return rows


def test_a_larger_active_space_widens_the_register_and_the_hamiltonian(spaces):
    qubits = [spaces[k][1] for k in ("reference", "one_virtual", "whole")]
    terms = [spaces[k][2] for k in ("reference", "one_virtual", "whole")]
    assert qubits == [8, 10, 12]
    assert terms[0] < terms[1] < terms[2]


def test_a_larger_active_space_lowers_the_adapt_energy(spaces):
    reference, one_virtual, whole = (spaces[k][0] for k in ("reference", "one_virtual", "whole"))
    # ADAPT-VQE is variational in the space it is given: each virtual orbital returns correlation.
    assert whole < one_virtual - 0.1 < reference - 0.2


def test_a_frozen_orbital_changes_the_energy_at_the_same_register_width(spaces):
    """Four active orbitals with the oxygen 2s orbital frozen are not the four lowest of the whole."""
    _, frozen = run({"frozen": 1, "orbitals": 4})
    assert frozen != pytest.approx(spaces["reference"][0], abs=1e-3)


@pytest.mark.parametrize("source", ["load_hamiltonian", "hamiltonian"])
def test_a_cached_or_operator_hamiltonian_has_no_orbitals_to_choose_from(spaces, tmp_path, source):
    """A qubit-Hamiltonian cache and an operator hold terms, not orbital integrals: the request
    used to be accepted and ignored, so every active space of a cached Hamiltonian gave the first
    one's energy. It is refused, and the Hamiltonian without the request still runs."""
    atoms = spaces["one_virtual"][3]
    if source == "load_hamiltonian":
        path = tmp_path / "water.parquet"
        atoms.calc.result.save_hamiltonian(str(path))
        supplied = {"load_hamiltonian": str(path)}
    else:
        supplied = {"hamiltonian": atoms.calc.result.qubit_hamiltonian(),
                    "n_spatial_orbitals": 5, "num_particles": (4, 4)}
    with pytest.raises(ValueError, match="active_space"):
        Mandacaru(method="adapt-vqe", active_space={"orbitals": 4}, **supplied)
    energy = Mandacaru(method="adapt-vqe", **supplied).run().optimal_energy
    assert energy == pytest.approx(spaces["one_virtual"][0], abs=1e-6)


def test_a_native_model_has_its_active_space_chosen_among_its_own_orbitals(spaces):
    """A model holds the integrals of its orbitals, so the space is applied to it (the core
    folded in): the five-orbital model restricted to its four lowest orbitals is the reference-only
    space of the whole molecule, and a selection that needs a reference refuses by name."""
    model = spaces["one_virtual"][3].calc.result.hamiltonian
    calc = Mandacaru(method="adapt-vqe", native_model=model, active_space={"orbitals": 4})
    assert calc.n_qubits == 8 and tuple(calc.num_particles) == (4, 4)
    assert calc.run().optimal_energy == pytest.approx(spaces["reference"][0], abs=1e-6)
    assert model.n_spatial_orbitals == 5, "the model that was given is not changed"
    frozen = Mandacaru(method="adapt-vqe", native_model=model, active_space={"frozen": 1, "orbitals": 3})
    assert frozen.n_qubits == 6 and tuple(frozen.num_particles) == (3, 3)
    # `set` re-runs the constructor with every argument as it was, the model and the space included.
    calc.set(max_iterations=3)
    assert calc.n_qubits == 8 and tuple(calc.num_particles) == (4, 4)
    with pytest.raises(ValueError, match="does not hold"):
        Mandacaru(method="adapt-vqe", native_model=model, active_space={"method": "mp2", "orbitals": 4})
    with pytest.raises(ValueError, match="auto"):
        Mandacaru(method="adapt-vqe", native_model=model, active_space={"frozen": "auto"})


def test_set_changes_the_active_space_without_a_calculation():
    """``calc.set(active_space=...)`` used to record the keyword and return the old energy: it now
    applies the option, so the register of the next calculation is the new space's."""
    calc = Mandacaru(method="adapt-vqe", basis=BASIS, grid_spacing=0.35, active_space={"orbitals": 5})
    assert calc.set(active_space={"orbitals": 4}) == {"active_space": {"orbitals": 4}}
    assert calc._active_spec == {"orbitals": 4}
    assert calc.set() == {}
