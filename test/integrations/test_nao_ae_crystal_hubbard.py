# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_crystal_hubbard.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""``hubbard_u`` on a ``NAO-AE`` crystal: the on-site energy is positive, the analytic force of a
compressed hydrogen bond in a small cell is pushed apart by it, the space group does not change the
energy, and the linear-response U of the shells is positive and finite."""

from __future__ import annotations

import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "SZ", "integration_level": 0, "points": 300}
U = {"H": {"l": "s", "U": 4.0}}
BOHR = 0.529177210903


DZP = {**BASIS, "size": "DZP"}


def dimer(hubbard_u=None, symmetry=True, bond=0.9, precision="float64", basis=BASIS):
    cell = 5.0 * BOHR
    atoms = Atoms("H2", positions=[[cell / 2, cell / 2, cell / 2 - bond * BOHR / 2], [cell / 2, cell / 2, cell / 2 + bond * BOHR / 2]], cell=[cell] * 3, pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=basis, kpts=(2, 1, 1), hubbard_u=hubbard_u, symmetry=symmetry, precision=precision, trace=False)
    return atoms


def test_the_on_site_energy_of_a_crystal_is_positive_and_raises_the_energy():
    plain, with_u = dimer(), dimer(U)
    shift = with_u.get_potential_energy() - plain.get_potential_energy()
    assert with_u.calc.result._raw["hubbard_energy_hartree"] > 1e-3
    assert shift > 0.01


def test_the_space_group_leaves_the_energy_of_a_hubbard_crystal_unchanged():
    full, grouped = dimer(U, symmetry=False), dimer(U, symmetry=True)
    assert abs(full.get_potential_energy() - grouped.get_potential_energy()) < 1e-6


def test_the_force_of_a_hubbard_crystal_pushes_a_compressed_bond_apart():
    atoms = dimer(U)
    forces = atoms.get_forces()
    assert forces[1, 2] > 0.05 and abs(forces[0, 2] + forces[1, 2]) < 1e-5


def test_the_response_u_of_a_hydrogen_molecule_in_a_cell_is_positive():
    atoms = dimer({"H": {"l": "s", "U": 0.0}}, bond=1.4, basis=DZP)
    atoms.get_potential_energy()
    rows = atoms.calc.hubbard_response(alphas=(0.05,))
    assert len(rows) == 1 and rows[0]["symbol"] == "H" and rows[0]["shells"] == 2
    assert rows[0]["chi0"] < 0 and rows[0]["chi"] < 0 and rows[0]["u"] > 0


def test_the_response_u_of_shells_that_span_the_basis_raises():
    atoms = dimer({"H": {"l": "s", "U": 0.0}}, bond=1.4)
    atoms.get_potential_energy()
    with pytest.raises((ValueError, RuntimeError)):
        atoms.calc.hubbard_response(alphas=(0.05,))


def test_the_float32_response_u_follows_the_float64_one_through_the_coupled_perturbed_route():
    rows = {}
    for precision in ("float64", "float32"):
        atoms = dimer({"H": {"l": "s", "U": 0.0}}, bond=1.4, basis=DZP, precision=precision)
        atoms.get_potential_energy()
        rows[precision] = atoms.calc.hubbard_response(alphas=(0.01,))[0]
    assert rows["float64"]["analytic"] and rows["float32"]["analytic"]
    assert rows["float64"]["u"] > 0 and abs(rows["float32"]["u"] - rows["float64"]["u"]) < 0.05 * rows["float64"]["u"]


def test_the_response_u_of_a_meta_gga_and_of_a_spinor_crystal_is_coupled_perturbed():
    rows = {}
    for name, xc, extra in (("meta", "r2scan", {}), ("spinor", "lda", {"relativity": "scalar", "spin_orbit": True})):
        atoms = dimer({"H": {"l": "s", "U": 0.0}}, bond=1.4, basis={**DZP, **extra})
        atoms.calc = Mandacaru(method="dft", xc=xc, basis={**DZP, **extra}, kpts=(2, 1, 1), hubbard_u={"H": {"l": "s", "U": 0.0}}, trace=False)
        atoms.get_potential_energy()
        rows[name] = atoms.calc.hubbard_response(alphas=(0.05,))[0]
    assert rows["meta"]["analytic"] and rows["spinor"]["analytic"]
    assert rows["meta"]["u"] > 0 and rows["spinor"]["u"] > 0


def test_the_response_u_of_a_metallic_chain_has_its_fermi_surface_term():
    atoms = Atoms("H", positions=[[1.6, 1.6, 0.5]], cell=[3.2, 3.2, 1.1], pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=DZP, kpts=(1, 1, 8), hubbard_u={"H": {"l": "s", "U": 0.0}}, trace=False)
    atoms.get_potential_energy()
    row = atoms.calc.hubbard_response(alphas=(0.05,))[0]
    assert row["chi0"] < 0 and row["chi"] < 0 and abs(row["chi"]) < abs(row["chi0"]) and row["u"] > 0


def test_the_response_u_of_a_spinor_crystal_is_that_of_the_restricted_one():
    rows = {}
    for spin_orbit in (False, True):
        atoms = dimer({"H": {"l": "s", "U": 0.0}}, bond=1.4, basis={**DZP, "relativity": "scalar", **({"spin_orbit": True} if spin_orbit else {})})
        atoms.get_potential_energy()
        rows[spin_orbit] = atoms.calc.hubbard_response(alphas=(0.05,))[0]
    assert rows[True]["u"] > 0 and abs(rows[True]["u"] - rows[False]["u"]) < 0.02 * rows[False]["u"]


def test_the_float32_forces_and_stress_of_a_hubbard_crystal_follow_the_float64_ones():
    out = {}
    for precision in ("float64", "float32"):
        atoms = dimer(U, precision=precision)
        out[precision] = (atoms.get_forces(), atoms.get_stress())
    assert out["float32"][0][1, 2] > 0.05
    assert abs(out["float32"][0][1, 2] - out["float64"][0][1, 2]) < 2e-3
    assert abs(out["float32"][1][2] - out["float64"][1][2]) < 2e-3 * abs(out["float64"][1][2]) + 1e-5


def test_a_hybrid_hubbard_crystal_on_a_k_mesh_reports_its_energy_per_cell():
    # H2: each atom holds half an electron per spin in its one s function, so n(1 - n) is not zero
    energies = {}
    for name, u in (("plain", None), ("u", U)):
        atoms = dimer(u, symmetry=False, bond=1.4)
        atoms.calc = Mandacaru(method="dft", xc="pbe0", basis=BASIS, kpts={"size": (2, 1, 1), "gamma": True}, hubbard_u=u, symmetry=False, trace=False)
        energies[name] = atoms.get_potential_energy()
    assert atoms.calc.result._raw["hubbard_energy_hartree"] > 1e-4 and energies["u"] > energies["plain"]


def ferromagnet(moments, xc="pbe", precision="float64", cell=6.0):
    atoms = Atoms("H", positions=[[cell / 2 * BOHR] * 3], cell=[cell * BOHR] * 3, pbc=True)
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(method="dft", xc=xc, precision=precision, basis={**DZP, "points": 150}, kpts=(1, 1, 1), hubbard_u={"H": {"l": "s", "U": 0.0}}, symmetry=False, trace=False)
    atoms.get_potential_energy()
    return atoms.calc.hubbard_response(alphas=(0.01,))[0]


def test_the_response_u_of_a_magnetized_spinor_crystal_is_the_collinear_one():
    collinear, spinor = ferromagnet([1.0]), ferromagnet([[0.6, 0.0, 0.8]])
    assert collinear["analytic"] and spinor["analytic"]
    assert abs(spinor["u"] - collinear["u"]) < 1e-3 * abs(collinear["u"]) and abs(spinor["chi"] - collinear["chi"]) < 1e-3 * abs(collinear["chi"])


def test_the_response_u_of_a_magnetized_spinor_meta_gga_is_the_collinear_one_and_coupled_perturbed():
    # r2SCAN: the kinetic energy density of each Pauli component is a variable of the kernel
    collinear, spinor = ferromagnet([1.0], "r2scan"), ferromagnet([[0.6, 0.0, 0.8]], "r2scan")
    assert collinear["analytic"] and spinor["analytic"]
    assert abs(spinor["u"] - collinear["u"]) < 1e-3 * abs(collinear["u"]) and abs(spinor["chi"] - collinear["chi"]) < 1e-3 * abs(collinear["chi"])
    single = ferromagnet([[0.6, 0.0, 0.8]], "r2scan", "float32")
    assert single["analytic"] and abs(single["u"] - spinor["u"]) < 0.05 * abs(spinor["u"])


def test_the_response_u_of_an_rvv10_crystal_is_coupled_perturbed_and_float32_follows_float64():
    # The pair sum runs at the default reach (8 Bohr) over the images of a 10 Bohr cell (a smaller
    # cell has more images in reach and the SCF alone takes minutes): the pair term moves the
    # Hubbard U of the hydrogen shell (31 eV in PBE) by a few percent.
    plain = ferromagnet([1.0], "pbe", cell=10.0)
    rows = {precision: ferromagnet([1.0], "pbe+rvv10", precision, cell=10.0) for precision in ("float64", "float32")}
    assert rows["float64"]["analytic"] and rows["float32"]["analytic"]
    row = rows["float64"]
    assert row["chi0"] < 0 and row["chi"] < 0 and abs(row["chi"]) < abs(row["chi0"]) and row["u"] > 0
    assert 1e-4 * plain["u"] < abs(row["u"] - plain["u"]) < 0.2 * plain["u"]
    assert abs(rows["float32"]["u"] - row["u"]) < 0.02 * row["u"] and abs(rows["float32"]["chi"] - row["chi"]) < 0.01 * abs(row["chi"])


def test_the_response_u_of_a_magnetized_spinor_hybrid_is_coupled_perturbed():
    # One hydrogen atom (one filled spinor band) with two s functions: the smallest hybrid crystal
    # whose shell has a response (the collinear equality is the Rust test of the same name)
    atoms = Atoms("H", positions=[[3.0 * BOHR] * 3], cell=[6.0 * BOHR] * 3, pbc=True)
    atoms.set_initial_magnetic_moments([[0.6, 0.0, 0.8]])
    basis = {"name": "NAO-AE", "size": (2, 0), "integration_level": 0, "points": 150}
    atoms.calc = Mandacaru(method="dft", xc="pbe0", basis=basis, kpts=(1, 1, 1), hubbard_u={"H": {"l": "s", "U": 0.0}}, symmetry=False, trace=False)
    atoms.get_potential_energy()
    row = atoms.calc.hubbard_response(alphas=(0.01,))[0]
    # the exchange kernel of a hybrid enhances the response: U is not positive here
    assert row["analytic"] and row["chi0"] < 0 and row["chi"] < 0 and abs(row["u"]) > 0.1


def test_a_hubbard_crystal_of_a_quantum_method_raises():
    atoms = dimer()
    with pytest.raises((NotImplementedError, ValueError)):
        atoms.calc = Mandacaru(method="vqe", basis=BASIS, kpts=(1, 1, 1), hubbard_u=U, trace=False)
        atoms.get_potential_energy()
