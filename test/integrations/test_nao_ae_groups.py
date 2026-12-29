# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_groups.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The point group of an all-electron molecule through ``Mandacaru(symmetry=...)``: the sweeps over the
wedge of the grid's group (``symmetry=True``, the default) give the energy and the forces of the whole
grid, for a closed shell, for a spin-orbit molecule (the double group) and for a molecule turned off the
Cartesian axes, whose grid is oriented into the frame of its group."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600}


def water(symmetry, turn=None, xc="pbe"):
    atoms = molecule("H2O")
    atoms.set_cell([9.0] * 3)
    if turn is not None:
        atoms.rotate(turn[0], turn[1], center=(0, 0, 0))
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc=xc, basis=BASIS, grid_spacing=0.5, symmetry=symmetry, trace=False)
    return atoms


def test_the_wedge_of_water_gives_the_energy_and_forces_of_the_whole_grid():
    plain, grouped = water(False), water(True)
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-6)
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-5)


def test_water_turned_off_the_axes_has_the_energy_of_the_aligned_one_on_the_oriented_grid():
    aligned = water(True).get_potential_energy()
    turned = water(True, turn=(37.0, (1.0, 2.0, 3.0))).get_potential_energy()
    assert turned == pytest.approx(aligned, abs=1e-6)


def test_the_double_group_of_a_spin_orbit_molecule_gives_the_energy_and_forces_of_the_whole_grid():
    basis = {**BASIS, "relativity": "scalar", "spin_orbit": True}

    def hydrogen_bromide(symmetry):
        atoms = Atoms("BrH", positions=[[0, 0, 0], [0, 0, 1.45]], cell=[9.0] * 3)
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", basis=basis, grid_spacing=0.5, symmetry=symmetry, trace=False)
        return atoms

    plain, grouped = hydrogen_bromide(False), hydrogen_bromide(True)
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-6)
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-5)
    assert np.abs(grouped.get_forces()[:, :2]).max() < 1e-4


def test_the_pair_classes_of_the_wedge_give_the_hybrid_energy_of_water_on_the_whole_grid():
    plain, grouped = water(False, xc="pbe0"), water(True, xc="pbe0")
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-6)
    # The exact-exchange gradient sweeps the wedge too: the hybrid forces are the whole grid's.
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-5)


def hydrogen_bromide_cation(axis, symmetry):
    """The cation with a start moment of size one on the bromine along ``axis``: the open pi shell, split by the spin-orbit term."""
    atoms = Atoms("BrH", positions=[[0, 0, 0], [0, 0, 1.45]], cell=[9.0] * 3)
    atoms.center()
    atoms.set_initial_magnetic_moments(np.array([axis, [0.0, 0.0, 0.0]]))
    basis = {**BASIS, "size": "SZ", "relativity": "scalar", "spin_orbit": True}
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=basis, grid_spacing=0.5, charge=1, symmetry=symmetry, trace=False)
    return atoms.get_potential_energy()


def test_the_magnetic_group_of_a_spin_orbit_molecule_keeps_the_plain_energy_along_the_moment():
    # The moment along the bond (the easy axis of the spin-orbit term): the magnetic group sweeps
    # the wedge and the double-group blocks solve the spinor Fock matrix; the energy is the plain one.
    plain = hydrogen_bromide_cation([0.0, 0.0, 1.0], False)
    assert hydrogen_bromide_cation([0.0, 0.0, 1.0], True) == pytest.approx(plain, abs=1e-6)


def hydrogen_crystal(symmetry, **options):
    atoms = Atoms("H2", positions=[[1.3229, 1.3229, 0.8467], [1.3229, 1.3229, 1.8098]], cell=[2.6458] * 3, pbc=True)
    atoms.calc = Mandacaru(
        method="dft", xc="pbe", basis={**BASIS, "size": "SZ"}, kpts=(2, 2, 2), symmetry=symmetry, trace=False, **options
    )
    return atoms


def count_solves(monkeypatch):
    """The ``prepare_derivatives`` flag of every SCF the calculators ask of the native crystal."""
    from mandacaru.integrations import nao_ae_crystal

    calls = []
    real = nao_ae_crystal._native.nao_ae_crystal
    monkeypatch.setattr(
        nao_ae_crystal._native, "nao_ae_crystal", lambda *a, **k: calls.append(k["prepare_derivatives"]) or real(*a, **k)
    )
    return calls


def test_the_little_groups_of_a_k_mesh_give_the_plain_energy_and_forces_of_a_crystal():
    # The H2 crystal on a 2x2x2 mesh: each irreducible k-point sweeps the points irreducible under
    # its little group, and the energy and forces are those of the run without the space group.
    # The SCF tolerance is tight because a force is first order in the density error: at the default
    # 1e-8 the two runs stop 5e-6 eV/A apart, at 1e-10 2e-6 (a stop that depends on the last DIIS
    # step), at 1e-12 they agree to 2e-8 eV/A.
    tight = {"periodic_scf_options": {"tolerance": 1e-12}}
    plain, grouped = hydrogen_crystal(False, **tight), hydrogen_crystal(True, **tight)
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-7)
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-6)
    assert abs(plain.get_forces()[0, 2]) > 1e-3
    # The stress of the mesh run sweeps the little groups too (the whole-density terms on the
    # irreducible points of the space group).
    assert grouped.get_stress() == pytest.approx(plain.get_stress(), abs=1e-7)


def test_the_derivatives_of_a_crystal_come_from_the_one_solve_of_the_request(monkeypatch):
    # Forces and stress asked of a calculator ride on the SCF of the call (and on those after it), not on an
    # SCF of their own: the stress call solves once, told to prepare the derivatives, the forces and energy
    # after it solve nothing, and a moved geometry solves once more, told the same.
    calls = count_solves(monkeypatch)
    atoms = hydrogen_crystal(True)
    stress = atoms.get_stress()
    forces = atoms.get_forces()
    energy = atoms.get_potential_energy()
    assert calls == [True]
    atoms.positions[0, 2] += 0.02
    moved = atoms.get_potential_energy()
    assert calls == [True, True] and moved != energy
    assert abs(forces[0, 2]) > 1e-3 and np.all(np.isfinite(stress))
    # The same state from a calculator that was asked for the energy first: one solve not told of derivatives keeps
    # its converged state, and the forces and stress after it are a gradient sweep of that state (no second SCF).
    calls.clear()
    other = hydrogen_crystal(True)
    assert other.get_potential_energy() == pytest.approx(energy, abs=1e-9)
    assert other.get_forces() == pytest.approx(forces, abs=1e-6)
    assert other.get_stress() == pytest.approx(stress, abs=1e-8)
    assert calls == [False]


def hydrogen_chain():
    bohr = 0.529177210903
    atoms = Atoms("H2", positions=[[1.7, 1.7, 0.9], [1.7, 1.7, 2.5]], cell=[3.4] * 3, pbc=True)
    atoms.positions *= bohr
    atoms.cell *= bohr
    atoms.calc = Mandacaru(
        method="dft", xc="pbe0", basis={**BASIS, "size": "SZ"}, kpts={"size": (2, 1, 1), "gamma": True}, symmetry=False, trace=False
    )
    return atoms


# The energy and the forces of a hybrid on a mesh are those of the k-resolved exchange (no supercell), from one
# state whichever is asked for first (each order is its own test).
def test_a_hybrid_on_a_k_mesh_takes_its_forces_from_the_state_of_its_energy(monkeypatch):
    calls = count_solves(monkeypatch)
    atoms = hydrogen_chain()
    atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert calls == [False]
    assert abs(forces[0, 2]) > 1e-2 and forces[0, 2] == pytest.approx(-forces[1, 2], abs=1e-6)


def test_a_hybrid_on_a_k_mesh_asked_for_its_forces_first_solves_the_state_of_its_energy(monkeypatch):
    calls = count_solves(monkeypatch)
    forces_first = hydrogen_chain()
    forces = forces_first.get_forces()
    energy = forces_first.get_potential_energy()
    assert calls == [True]
    assert abs(forces[0, 2]) > 1e-2 and forces[0, 2] == pytest.approx(-forces[1, 2], abs=1e-6)
    assert hydrogen_chain().get_potential_energy() == pytest.approx(energy, abs=1e-6)


def test_a_moved_crystal_starts_from_the_state_of_the_last_geometry():
    # The next geometry step starts its self-consistency from the Fock matrices kept by the last one: fewer
    # iterations than a cold start at the same geometry, and the same energy. A move that breaks the symmetry (the
    # count of irreducible k-points changes) starts cold instead of raising.
    moved = hydrogen_crystal(True)
    moved.positions[0, 2] += 0.02
    cold_energy = moved.get_potential_energy()
    cold = moved.calc.result._raw["n_iterations"]
    warm = hydrogen_crystal(True)
    warm.get_potential_energy()
    warm.positions[0, 2] += 0.02
    assert warm.get_potential_energy() == pytest.approx(cold_energy, abs=1e-6)
    assert warm.calc.result._raw["n_iterations"] < cold
    warm.positions[0, 0] += 0.03
    assert np.isfinite(warm.get_potential_energy())
