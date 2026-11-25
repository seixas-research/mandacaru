"""Collinear magnetic crystals on a symmetry-reduced k mesh, through ``Mandacaru(method="dft")``.

A collinear moment pattern keeps the operations that map every atom onto an atom of the same element and the same
initial moment (the moment-preserving subgroup of the magnetic group: an operation that sends a moment to its opposite
would need a spin flip of the channels and is not kept). The reference of every number is the same crystal with
``symmetry=False``, which keeps the whole mesh for a magnetic crystal. The energies, the occupation matrices and the
magnetization of the cubic cells are gated in Rust (``periodic_magnetic_symmetry.rs``); here are the group sizes,
the total magnetic moment, the forces and the stress. Needs ``MANDACARU_PAW_PATH``.
"""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV

pytestmark = pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"), reason="MANDACARU_PAW_PATH is not set")

SZ = {"name": "PAW-LCAO", "size": "SZ"}
SCF = {"max_iterations": 300, "tolerance": 1e-10, "density_tolerance": 5e-10, "mixing": 0.25, "history": 7,
       "width_ha": 0.05 / HARTREE_TO_EV}
SMEARING = {"method": "fermi-dirac", "width": 0.05}


def calculator(symmetry, mesh, grid_spacing, **options):
    return Mandacaru(method="dft", xc="lda", basis=SZ, trace=False, grid_spacing=grid_spacing, smearing=SMEARING,
                     kpts={"size": mesh, "gamma": True}, symmetry=symmetry, periodic_scf_options=SCF, **options)


def triangle(symmetry, moments=(0.5, 0.5, 0.5), mesh=(2, 2, 1)):
    """Three Ni around a threefold axis (D3h), plain DFT: the quadrature is exactly invariant under its operations."""
    a, c, x = 5.0, 3.9, 0.28
    atoms = Atoms("Ni3", cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]], pbc=True,
                  scaled_positions=[[x, 0, 0], [0, x, 0], [-x, -x, 0]])
    atoms.set_initial_magnetic_moments(list(moments))
    atoms.calc = calculator(symmetry, mesh, 0.42)
    return atoms


def operations(atoms):
    group = atoms.calc.periodic_problem.symmetry
    return 0 if group is None else group.n_operations


def kpoints(atoms):
    return len(atoms.calc.periodic_problem.kpoints)


def nickel_oxide(symmetry, moments=(2.0, -2.0, 0.0, 0.0), shift=0.15, grid_spacing=0.37):
    """Rocksalt NiO in the four-atom rhombohedral cell of the type-II antiferromagnet, Dudarev U = 6 eV, one oxygen moved
    by ``shift`` A along [111] (the threefold axis stays: a force along it, 6 operations with the moments)."""
    a = 4.17
    cell = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) * a / 2
    positions = np.array([[0, 0, 0], [0, a / 2, a / 2], [a / 2, 0, 0], [a / 2, a / 2, a / 2]], dtype=float)
    positions[2] += shift * np.ones(3) / np.sqrt(3)
    atoms = Atoms("Ni2O2", cell=cell, positions=positions, pbc=True)
    atoms.set_initial_magnetic_moments(list(moments))
    atoms.calc = calculator(symmetry, (2, 2, 2), grid_spacing, hubbard_u={"Ni": {"l": "d", "U": 6.0}})
    return atoms


def ferromagnetic_nickel(symmetry):
    """fcc Ni, 0.6 mu_B per atom (ASE's default), Dudarev U = 4 eV, 2x2x2: 8 points whole, 3 on the wedge."""
    atoms = bulk("Ni", "fcc", a=3.52)
    atoms.set_initial_magnetic_moments([0.6])
    atoms.calc = calculator(symmetry, (2, 2, 2), 0.4, hubbard_u={"Ni": {"l": "d", "U": 4.0}})
    return atoms


def three_fold_average_forces(forces):
    """The force of an atom on the threefold axis [111] (or mapped onto itself by it): along [111]."""
    return np.array([[np.mean(f)] * 3 for f in forces])


# --------------------------------------------------------------------------- #
# The negative control: the pattern selects the group.
# --------------------------------------------------------------------------- #


def test_a_moment_pattern_keeps_only_the_operations_that_preserve_it():
    """12 operations for the uniform pattern and for none, 4 once one site is flipped (the mirror through it and the plane of
    the atoms): the group follows the moments, not the geometry."""
    counts = {}
    for name, moments in (("ferro", (0.5, 0.5, 0.5)), ("flipped", (0.5, 0.5, -0.5)), ("none", (0.0, 0.0, 0.0))):
        atoms = triangle(True, moments)
        atoms.get_potential_energy()
        counts[name] = operations(atoms)
    assert counts == {"ferro": 12, "flipped": 4, "none": 12}


def test_a_magnetic_crystal_with_symmetry_off_keeps_the_whole_mesh():
    whole = triangle(False)
    whole.get_potential_energy()
    assert operations(whole) == 0 and kpoints(whole) == 4


# --------------------------------------------------------------------------- #
# (c) Plain DFT, hexagonal: the discretization carries the operations, the gates are tight.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def triangle_whole():
    atoms = triangle(False)
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def triangle_reduced():
    atoms = triangle(True)
    atoms.get_potential_energy()
    return atoms






# --------------------------------------------------------------------------- #
# (b) Ferromagnetic fcc Ni with +U, cubic: the whole mesh breaks the cubic symmetry at the floor of the sphere quadrature.
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# (a) Antiferromagnetic NiO with +U, cubic: forces and stress against the threefold average of the whole mesh.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def oxide_whole():
    atoms = nickel_oxide(False)
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def oxide_reduced():
    atoms = nickel_oxide(True)
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def oxide_force_whole(oxide_whole):
    return oxide_whole.get_forces()


@pytest.fixture(scope="module")
def oxide_force_reduced(oxide_reduced):
    return oxide_reduced.get_forces()




