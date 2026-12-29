# -*- coding: utf-8 -*-
# file: test/core/test_finite_size.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Finite-size corrections of a NAO-AE crystal: :mod:`mandacaru.core.finite_size`.

The corrections themselves are native; these runs check them through
``Mandacaru(...).finite_size_correction``. A localized two-electron state has a known image
term, which MPC and CCMH both remove and which falls with the volume of the cell.
"""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.core.finite_size import CCMHCorrection, FiniteSizeCorrection, KZKCorrection

OPTIMIZER = {"method": "SLSQP", "maxiter": 300, "tol": 1e-10}
SZ = {"name": "NAO-AE", "size": "SZ"}
# The coarse grid for the boxes, chains and layers: one test stays well inside its time limit.
COARSE = {**SZ, "integration_level": 0}
# The chains also take a shorter reach (onset and width in Angstrom): fewer images of every point.
CHAIN = {**COARSE, "onset": 1.6, "width": 1.0}


def solved(atoms, **options):
    options.setdefault("basis", SZ)
    atoms.calc = Mandacaru(trace=False, optimizer=OPTIMIZER, **options)
    atoms.get_potential_energy()
    return atoms.calc


def h2_cube(side, **options):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[side] * 3, pbc=True)
    return solved(atoms, method="vqe", basis=COARSE, **options)


@pytest.fixture(scope="module")
def cubes():
    """H2 in two cubes, 5 and 7 Angstrom."""
    return h2_cube(5.0), h2_cube(7.0)


@pytest.fixture(scope="module")
def corrections(cubes):
    return [{s: calc.finite_size_correction(s) for s in ("mpc", "ccmh", "kzk")} for calc in cubes]


def h2_chain(length, **options):
    """H2 along a chain of period ``length``."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[length, 6.0, 6.0], pbc=[True, False, False])
    return solved(atoms, method="vqe", basis=CHAIN, **options)


def h2_layer(length, axis, **options):
    """H2 along ``axis`` in a square layer of period ``length`` (``axis=2``: normal to it)."""
    positions = [[0, 0, 0], [0, 0, 0]]
    positions[1][axis] = 0.74
    atoms = Atoms("H2", positions=positions, cell=[length, length, 6.0], pbc=[True, True, False])
    return solved(atoms, method="vqe", basis=COARSE, **options)


def images(calc):
    return {s: calc.finite_size_correction(s) for s in ("mpc", "ccmh")}


@pytest.fixture(scope="module")
def short_chain():
    return images(h2_chain(4.5))


@pytest.fixture(scope="module")
def long_chain():
    return images(h2_chain(6.0))


@pytest.fixture(scope="module")
def long_layer():
    """H2 lying in the layer of period 7 Angstrom."""
    return images(h2_layer(7.0, 0))


def test_a_chain_ccmh_agrees_with_mpc_and_attracts_dipoles_along_the_chain(long_chain):
    # The images of a bond along the chain lower the periodic energy: the correction is positive.
    assert long_chain["mpc"].correction > 0.0
    assert long_chain["ccmh"].correction == pytest.approx(long_chain["mpc"].correction, rel=0.2)


def test_the_chain_corrections_vanish_with_the_period(short_chain, long_chain):
    for scheme in ("mpc", "ccmh"):
        assert 0.0 < long_chain[scheme].correction < 0.5 * short_chain[scheme].correction, scheme


def test_a_layer_ccmh_agrees_with_mpc_for_a_bond_in_the_layer(long_layer):
    # Dipoles in the plane attract their images.
    assert long_layer["mpc"].correction > 0.0
    assert long_layer["ccmh"].correction == pytest.approx(long_layer["mpc"].correction, rel=0.2)


def test_a_layer_ccmh_agrees_with_mpc_for_a_bond_across_the_layer():
    across = images(h2_layer(7.0, 2))
    # Dipoles normal to the plane repel their images.
    assert across["mpc"].correction < 0.0
    assert across["ccmh"].correction == pytest.approx(across["mpc"].correction, rel=0.3)


def test_the_layer_corrections_vanish_with_the_period(long_layer):
    short = images(h2_layer(5.0, 0))
    for scheme in ("mpc", "ccmh"):
        assert 0.0 < long_layer[scheme].correction < 0.5 * short[scheme].correction, scheme


def test_the_corrected_energy_of_a_box_is_that_of_the_molecule(cubes, corrections):
    # No kinetic term is missing: the potential correction alone brings the box to the molecule.
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.center(vacuum=4.0)
    molecule = solved(atoms, method="vqe", basis=COARSE).results["energy"]
    large = corrections[1]["mpc"]
    assert cubes[1].results["energy"] - molecule < -0.1
    assert large.corrected_energy_per_cell * 27.211386 == pytest.approx(molecule, abs=0.02)


def test_kzk_warns_for_a_molecule_in_a_box(cubes):
    with pytest.warns(RuntimeWarning, match="outside its domain"):
        result = cubes[0].finite_size_correction("kzk")
    assert not result.reliable
    # The bulk branch is the image term; the tail of fractional electrons has the other sign.
    assert result.correction_beyond_gamma < 0.0 < result.correction - result.correction_beyond_gamma
    assert result.electrons_beyond_gamma > 0.1
    assert result.warning


def test_the_kzk_integral_does_not_depend_on_the_grid_level():
    # Every ray is cut where the integrand jumps, so a finer grid returns the same number.
    values = []
    for level in (0, 1):
        atoms = Atoms("He", positions=[[0, 0, 0]], cell=[5.0] * 3, pbc=True)
        calc = solved(atoms, method="vqe", basis={**SZ, "integration_level": level})
        values.append(calc.finite_size_correction("kzk"))
    assert values[0].electrons_beyond_gamma > 0.05
    assert values[1].correction == pytest.approx(values[0].correction, abs=1e-6)


def all_three(positions, cell):
    """The three corrections of H2 in a layer of the given geometry."""
    atoms = Atoms("H2", positions=positions, cell=cell, pbc=[True, True, False])
    calc = solved(atoms, method="vqe", basis=COARSE)
    return {s: calc.finite_size_correction(s).correction for s in ("mpc", "ccmh", "kzk")}


# H2 along x in a square layer of period 5 Angstrom, and the same crystal moved.
LAYER_POSITIONS = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
LAYER_CELL = np.diag([5.0, 5.0, 6.0])


def turned(vectors, degrees):
    """``vectors`` (rows) turned about the layer normal."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return vectors @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def unmoved_layer():
    return all_three(LAYER_POSITIONS, LAYER_CELL)


# A quantum method solves its crystal as one Gamma supercell without a space group, so these
# check that the corrections of equivalent structures agree: there is no reduced mesh to compare.
@pytest.mark.parametrize("positions, cell, tolerance", [
    pytest.param(LAYER_POSITIONS + [1.5, 0.85, 0.0], LAYER_CELL, 1e-5, id="translation"),
    pytest.param(turned(LAYER_POSITIONS, 90.0), LAYER_CELL, 1e-5, id="square-layer-quarter-turn"),
    pytest.param(turned(LAYER_POSITIONS, 30.0), turned(LAYER_CELL, 30.0), 2e-5, id="rigid-rotation"),
])
def test_an_equivalent_structure_has_the_same_corrections(unmoved_layer, positions, cell, tolerance):
    for scheme, correction in all_three(positions, cell).items():
        assert correction == pytest.approx(unmoved_layer[scheme], abs=tolerance), scheme


def test_every_scheme_runs_on_the_default_basis(cubes, corrections):
    energy = cubes[0].results["energy"]
    classes = {"mpc": FiniteSizeCorrection, "ccmh": CCMHCorrection, "kzk": KZKCorrection}
    for scheme, result in corrections[0].items():
        assert isinstance(result, classes[scheme])
        assert result.n_electrons == pytest.approx(2.0, abs=1e-3)
        assert result.n_cells == 1
        assert result.correction_per_cell == result.correction
        # The record is in Hartree, the calculator's energy in eV.
        assert result.energy_per_cell * 27.211386 == pytest.approx(energy, rel=1e-6)
        assert result.corrected_energy_per_cell == pytest.approx(result.energy_per_cell + result.correction)
        assert result.summary()


def test_mpc_and_ccmh_remove_the_same_image_term_which_falls_with_the_volume(corrections):
    small, large = corrections
    for scheme in ("mpc", "ccmh"):
        assert small[scheme].correction > 0.0, scheme
        ratio = large[scheme].correction / small[scheme].correction
        assert ratio == pytest.approx((5.0 / 7.0) ** 3, rel=0.25), scheme
    for results in corrections:
        assert results["mpc"].correction == pytest.approx(results["ccmh"].correction, rel=0.3)
    # KZK of a molecule in a box changes sign between these two cubes: only its size is bounded.
    assert all(abs(results["kzk"].correction) < 0.01 for results in corrections)


def test_float32_reproduces_the_corrections(corrections):
    calc = h2_cube(5.0, precision="float32")
    for scheme, reference in corrections[0].items():
        result = calc.finite_size_correction(scheme)
        assert result.correction == pytest.approx(reference.correction, rel=0.02, abs=1e-4), scheme


def test_a_k_mesh_gives_the_correction_per_primitive_cell():
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[1.8, 4.0, 4.0], pbc=True)
    calc = solved(atoms, method="adapt-vqe", kpts={"size": (2, 1, 1), "gamma": True})
    results = {s: calc.finite_size_correction(s) for s in ("mpc", "ccmh", "kzk")}
    for scheme, result in results.items():
        assert result.n_cells == 2
        assert result.n_electrons == pytest.approx(2.0, abs=1e-3), scheme
        assert result.correction_per_cell == pytest.approx(result.correction / 2)
    assert results["mpc"].correction == pytest.approx(results["ccmh"].correction, rel=0.1)


def test_an_active_space_of_every_orbital_changes_nothing(corrections):
    calc = h2_cube(5.0, active_space={"frozen": 0, "orbitals": 2})
    for scheme, reference in corrections[0].items():
        result = calc.finite_size_correction(scheme)
        assert result.n_electrons == pytest.approx(2.0, abs=1e-3), scheme
        assert result.correction == pytest.approx(reference.correction, abs=1e-5), scheme


def test_a_grid_supercell_gives_the_same_image_term_by_mpc_and_ccmh():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6.0] * 3, pbc=True)
    atoms.calc = Mandacaru(method="vqe", crystal_orbitals="real-space", basis="sto-3g",
                           grid_spacing=0.4, trace=False, optimizer=OPTIMIZER)
    atoms.get_potential_energy()
    results = {s: atoms.calc.finite_size_correction(s) for s in ("mpc", "ccmh", "kzk")}
    for scheme, result in results.items():
        assert result.n_electrons == pytest.approx(2.0, abs=1e-5), scheme
    assert results["mpc"].correction > 0.0
    assert results["mpc"].correction == pytest.approx(results["ccmh"].correction, rel=0.15)


def test_an_unknown_scheme_names_all_three(cubes):
    with pytest.raises(ValueError, match="mpc.*ccmh.*kzk"):
        cubes[0].finite_size_correction("nonesuch")
