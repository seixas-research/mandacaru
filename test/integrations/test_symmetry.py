"""The ASE symmetry constraint (``_native.SymmetryConstraint``) on structures alone.

The projection itself is gated in Rust (``crates/mandacaru-core/tests/molecular/point_group.rs`` and
``periodic/periodic_point_group.rs``: covariance, idempotence, the refusals); here the constraint is
attached to ASE ``Atoms``, and what ASE does with it (a force, a step, a copy, a selection) goes
through the native call. The forces come from a test calculator with a deliberately asymmetric
part, so no SCF runs: the constraint is a property of the geometry and the forces it is handed, not
of the method. The last tests go through the calculator's own door, ``symmetry_constraint()``,
which adds the checks only the calculator can make (its basis) and passes its spinor flag; they
need the PAW-LCAO datasets (``MANDACARU_PAW_PATH``) to build the calculator.
"""

import copy

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from ase.optimize import BFGS

from mandacaru import Mandacaru, _native
from mandacaru.structure import geometry_value

#: Water in the xz plane, Angstrom: C2 about z, mirrors xz and yz.
WATER = [[0.0, 0.0, 0.119], [0.757, 0.0, -0.477], [-0.757, 0.0, -0.477]]
#: A force that breaks the group: every atom a different vector.
SKEW = np.array([[0.0, 0.3, 0.05], [0.2, 0.0, 0.1], [0.0, -0.1, 0.0]])


class Skewed(Calculator):
    """A harmonic restoring force toward the starting geometry plus a constant asymmetric part."""

    implemented_properties = ["energy", "forces"]
    skew = SKEW

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0, "forces": -(atoms.positions - np.array(WATER)) + self.skew}


class Symmetric(Skewed):
    """The same restoring force with no asymmetric part: a symmetric displacement keeps the group."""

    skew = np.zeros((3, 3))


def constraint(atoms):
    geometry = geometry_value(atoms)
    return _native.SymmetryConstraint(
        geometry.native(), moments=geometry.magnetic_moments, moment_vectors=geometry.moment_vectors,
    )


def water(constrained):
    atoms = Atoms("OHH", positions=WATER)
    if constrained:
        atoms.set_constraint(constraint(atoms))
    atoms.calc = Skewed()
    return atoms


def broken_symmetry(positions):
    """The largest violation of C2 (x, y -> -x, -y with the hydrogens swapped), the xz mirror and
    the yz mirror of water, by the positions alone."""
    o, h1, h2 = np.asarray(positions)
    return max(
        abs(o[0]), abs(o[1]), abs(h1[1]), abs(h2[1]), abs(h1[0] + h2[0]), abs(h1[2] - h2[2]),
    )


def test_forces_are_projected_onto_the_symmetric_subspace_and_the_calculator_is_untouched():
    atoms = water(constrained=True)
    raw = atoms.get_forces(apply_constraint=False)
    projected = atoms.get_forces()
    assert broken_symmetry(raw) > 0.05
    assert broken_symmetry(projected) < 1e-14
    # The oxygen keeps only its z force, the hydrogens a mirror pair of x forces and one z force.
    assert projected[0, 0] == pytest.approx(0, abs=1e-14) and projected[0, 1] == pytest.approx(0, abs=1e-14)
    assert projected[1, 0] == pytest.approx(-projected[2, 0], abs=1e-14)
    # Projecting the projection changes nothing (a few units of the last place: the rotation
    # matrices of the group are orthogonal to about 1e-16).
    again = projected.copy()
    atoms.constraints[0].adjust_forces(atoms, again)
    assert np.max(np.abs(again - projected)) < 1e-14
    # Without the constraint, the same calculator returns the raw forces bit for bit.
    assert np.array_equal(water(constrained=False).get_forces(), raw)
    # Three symmetric displacements remain of nine: the thermostat's count of freedom follows.
    assert atoms.get_number_of_degrees_of_freedom() == 3


def test_the_force_the_constraint_discarded_is_reported():
    atoms = water(constrained=True)
    held = atoms.constraints[0]
    assert held.discarded_force is None
    # A force that already holds the group (both hydrogens lifted alike, restored symmetrically):
    # nothing is discarded.
    atoms.calc = Symmetric()
    atoms.set_positions(np.array(WATER) + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.0, 0.0, 0.05]]))
    atoms.get_forces()
    assert held.discarded_force == pytest.approx(0.0, abs=1e-14)
    # A symmetry-breaking force: the discarded part is the largest per-atom norm of raw minus
    # projected, read from the arrays ASE hands back.
    atoms.calc = Skewed()
    atoms.set_positions(np.array(WATER))
    raw = atoms.get_forces(apply_constraint=False)
    projected = atoms.get_forces()
    expected = np.max(np.linalg.norm(raw - projected, axis=1))
    assert expected > 0.05
    assert held.discarded_force == pytest.approx(expected, abs=1e-14)


def test_two_bfgs_steps_keep_the_group_and_without_the_constraint_they_do_not():
    kept, free = water(constrained=True), water(constrained=False)
    for atoms in (kept, free):
        BFGS(atoms, logfile=None).run(fmax=1e-12, steps=2)
    assert broken_symmetry(kept.positions) < 1e-12
    assert broken_symmetry(free.positions) > 1e-3
    assert not np.allclose(kept.positions, np.array(WATER))


def test_momenta_are_projected_like_forces_for_dynamics():
    atoms = water(constrained=True)
    atoms.set_momenta(SKEW)
    assert broken_symmetry(atoms.get_momenta()) < 1e-14
    assert np.max(np.abs(atoms.get_momenta())) > 0.05


def test_a_copy_of_the_atoms_keeps_the_constraint():
    atoms = water(constrained=True)
    for duplicate in (atoms.copy(), copy.deepcopy(atoms)):
        assert len(duplicate.constraints) == 1
        duplicate.set_positions(duplicate.positions + SKEW)
        assert broken_symmetry(duplicate.positions) < 1e-12


def test_a_structure_with_no_symmetry_is_refused_by_name():
    atoms = Atoms("CFClBr", positions=[[0, 0, 0], [1.3, 0.2, 0.1], [-0.4, 1.5, 0.3], [0.2, -0.5, 1.7]])
    with pytest.raises(NotImplementedError, match="no symmetry to keep"):
        constraint(atoms)


def test_initial_moments_are_refused_by_name_where_the_operations_are_not_filtered_by_them():
    molecule = Atoms("OHH", positions=WATER, magmoms=[0.0, 1.0, -1.0])
    with pytest.raises(NotImplementedError, match="molecule with initial magnetic moments"):
        constraint(molecule)
    crystal = Atoms(
        "CsClCl", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.3], [0.5, 0.5, 0.7]],
        cell=[2.6, 2.6, 3.4], pbc=True, magmoms=[0.0, 1.0, -1.0],
    )
    with pytest.raises(NotImplementedError, match="needs `spinor=`"):
        constraint(crystal)
    # With the spinor flag given the group is the setup's: opposite anion moments halve it.
    geometry = geometry_value(crystal)
    kept = _native.SymmetryConstraint(
        geometry.native(), moments=geometry.magnetic_moments, spinor=False)
    assert kept.order == 8


def test_a_structure_that_left_the_group_is_refused_naming_the_operation():
    atoms = water(constrained=True)
    atoms.positions[1, 0] += 0.05
    with pytest.raises(NotImplementedError, match=r"no longer holds the symmetry.*operation"):
        atoms.get_forces()


def test_a_trajectory_is_written_without_the_constraint_and_reads_back(tmp_path):
    # The constraint has no `todict`, so ASE writes the frames and leaves it out.
    atoms = water(constrained=True)
    path = tmp_path / "water.traj"
    BFGS(atoms, logfile=None, trajectory=str(path)).run(fmax=1e-12, steps=1)
    frames = read(path, ":")
    assert len(frames) == 2 and frames[-1].constraints == []
    assert broken_symmetry(frames[-1].positions) < 1e-12


def test_what_ase_cannot_follow_is_refused_and_not_dropped_silently():
    atoms = water(constrained=True)
    # ASE drops a constraint whose `index_shuffle` raises NotImplementedError; this one raises
    # ValueError, so a selection of atoms is an error and not an unconstrained structure.
    with pytest.raises(ValueError, match="cannot follow a selection"):
        atoms[[0, 1]]


def tetragonal():
    """A cation and two anions in a tetragonal cell: 16 operations, a force along z on the anions."""
    atoms = Atoms(
        "CsClCl", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.3], [0.5, 0.5, 0.7]],
        cell=[2.6, 2.6, 3.4], pbc=True,
    )
    atoms.set_constraint(constraint(atoms))
    return atoms


def test_a_crystal_keeps_its_space_group_through_a_step_and_refuses_a_change_of_cell():
    atoms = tetragonal()
    assert "P4/mmm" in repr(atoms.constraints[0]) and atoms.constraints[0].order == 16
    step = atoms.positions + np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [-0.1, 0.0, 0.1]])
    atoms.set_positions(step)
    # Only the anions' z displacements survive, and they are opposite.
    moved = atoms.positions - tetragonal().positions
    assert np.max(np.abs(moved[:, :2])) < 1e-14 and abs(moved[0, 2]) < 1e-14
    assert moved[1, 2] == pytest.approx(-moved[2, 2], abs=1e-14)
    with pytest.raises(NotImplementedError, match="keeps the cell"):
        atoms.set_cell([2.7, 2.6, 3.4])
    with pytest.raises(NotImplementedError, match="supercell"):
        atoms.repeat(2)


def test_the_symmetry_detection_runs_without_a_context_of_its_own():
    atoms = Atoms(
        "CsClCl", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.3], [0.5, 0.5, 0.7]],
        cell=[2.6, 2.6, 3.4], pbc=True,
    )
    assert "P4/mmm" in _native.crystal_symmetry(geometry_value(atoms).native())["international"]


def attached(basis={"name": "PAW-LCAO", "size": "SZ"}, **atoms_options):
    """Water, or a cesium chloride crystal when ``cell`` is given, with a calculator attached."""
    if "cell" in atoms_options:
        atoms = Atoms("CsClCl", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.3], [0.5, 0.5, 0.7]],
                      pbc=True, **atoms_options)
    else:
        atoms = Atoms("OHH", positions=WATER, **atoms_options)
    atoms.calc = Mandacaru(method="dft", basis=basis, grid_spacing=0.3, trace=False)
    return atoms


def test_the_calculator_hands_out_the_constraint_of_its_structure():
    atoms = attached(basis={"name": "PAW-LCAO", "size": "SZ"})
    held = atoms.calc.symmetry_constraint()
    assert held.order == 4 and "C2v" in held.label
    forces = SKEW.copy()
    held.adjust_forces(atoms, forces)
    assert broken_symmetry(forces) < 1e-14


def test_the_calculator_passes_its_spinor_flag_and_its_moments_to_the_constraint():
    atoms = attached(basis={"name": "PAW-LCAO", "size": "SZ"}, cell=[2.6, 2.6, 3.4],
                     magmoms=[0.0, 1.0, -1.0])
    # Scalar-relativistic datasets: the collinear magnetic group, half of the 16 operations.
    assert atoms.calc.symmetry_constraint().order == 8
    molecule = attached(basis={"name": "PAW-LCAO", "size": "SZ"}, magmoms=[0.0, 1.0, -1.0])
    with pytest.raises(NotImplementedError, match="molecule with initial magnetic moments"):
        molecule.calc.symmetry_constraint()


def test_the_calculator_refuses_the_constraint_outside_a_paw_basis():
    with pytest.raises(ValueError, match="PAW-LCAO, UPAW-LCAO or NAO-AE"):
        attached(basis="HAO").calc.symmetry_constraint()
