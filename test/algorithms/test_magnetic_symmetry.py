"""Collinear magnetic crystals on a symmetry-reduced k mesh, through ``Mandacaru(method="dft")``.

A collinear moment pattern keeps the operations that map every atom onto an atom of the same element and the same
initial moment (the moment-preserving subgroup of the magnetic group), and, in a plain DFT run, the operations that
send a moment to its opposite together with the exchange of the two spin channels, where they list fewer points of
the mesh. A DFT+U run keeps the first set only: its shell occupations are not averaged with the exchange. The reference of every number is the same crystal with
``symmetry=False``, which keeps the whole mesh for a magnetic crystal. The energies, the occupation matrices and the
magnetization of the cubic cells are gated in Rust (``periodic_magnetic_symmetry.rs``, and
``periodic_spin_flip_symmetry.rs`` for the exchange); here are the group sizes, the total magnetic moment, the forces
and the stress. Needs ``MANDACARU_PAW_PATH``.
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


#: One iteration: the group and the mesh a run keeps are fixed by its setup, so the tests that read them
#: stop after the first step instead of converging.
SETUP_ONLY = {"max_iterations": 1}


def calculator(symmetry, mesh, grid_spacing, **options):
    options.setdefault("periodic_scf_options", SCF)
    return Mandacaru(method="dft", xc="lda", basis=SZ, trace=False, grid_spacing=grid_spacing, smearing=SMEARING,
                     kpts={"size": mesh, "gamma": True}, symmetry=symmetry, **options)


def triangle(symmetry, moments=(0.5, 0.5, 0.5), mesh=(2, 2, 1), **options):
    """Three Ni around a threefold axis (D3h), plain DFT: the quadrature is exactly invariant under its operations."""
    a, c, x = 5.0, 3.9, 0.28
    atoms = Atoms("Ni3", cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]], pbc=True,
                  scaled_positions=[[x, 0, 0], [0, x, 0], [-x, -x, 0]])
    atoms.set_initial_magnetic_moments(list(moments))
    atoms.calc = calculator(symmetry, mesh, 0.42, **options)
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
        atoms = triangle(True, moments, periodic_scf_options=SETUP_ONLY)
        atoms.get_potential_energy()
        counts[name] = operations(atoms)
    assert counts == {"ferro": 12, "flipped": 4, "none": 12}


def test_a_magnetic_crystal_with_symmetry_off_keeps_the_whole_mesh():
    whole = triangle(False, periodic_scf_options=SETUP_ONLY)
    whole.get_potential_energy()
    assert operations(whole) == 0 and kpoints(whole) == 4


def hydrogen_pair(symmetry, **options):
    """Two H atoms of opposite moment on the body diagonal of a cubic cell (6.5 bohr), 3 x 3 x 3 Gamma mesh, on a grid
    of 12 nodes a side (an even count: the translation that swaps the atoms is half a cell, a node)."""
    atoms = Atoms("H2", cell=[3.44] * 3, pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]])
    atoms.set_initial_magnetic_moments([0.8, -0.8])
    atoms.calc = calculator(symmetry, (3, 3, 3), 0.29, **options)
    return atoms


def test_a_swap_that_saves_no_k_point_is_not_kept(tmp_path):
    """The translation that swaps the two atoms reverses both moments, so it could be kept with the exchange of the
    up and down channels (96 operations), but its rotation is the identity: the 27 points are 4 either way. The setup
    keeps the 48 operations that preserve each moment, and the run log and the calculator's views say so. The cell
    moment is zero, and the whole mesh's energy is reproduced. ``symmetry="time_reversal"`` keeps no operation and
    halves the 27 points of the whole mesh to 14."""
    from mandacaru.utils import parse_output

    log = str(tmp_path / "pair.txt")
    reduced, whole, paired = hydrogen_pair(True, txt=log), hydrogen_pair(False), hydrogen_pair("time_reversal")
    energy, whole_energy, paired_energy = (atoms.get_potential_energy() for atoms in (reduced, whole, paired))
    assert operations(reduced) == 48 and kpoints(reduced) == 4
    assert operations(whole) == 0 and kpoints(whole) == 27
    assert operations(paired) == 0 and kpoints(paired) == 14
    symmetry = parse_output(log)["symmetry"]
    assert "are not used (they would not reduce the k mesh" in symmetry["kmesh_symmetry"]
    assert symmetry["magnetic_operations"] == "48 unitary, 0 anti-unitary"
    # The views follow the same rule: the swap is not in the group, nor in the reduction of the mesh.
    assert reduced.calc.symmetry().n_unitary == 48
    assert len(reduced.calc.irreducible_zone().kpoints) == 4
    assert abs(reduced.calc.results["magmom"]) < 1e-6
    assert abs(whole_energy - energy) < 1e-7 and abs(paired_energy - energy) < 1e-7


def plaquette(symmetry, element="H", **options):
    """Four ``element`` atoms (H unless said) at ``(+-1/4, 0, 0)`` and ``(0, +-1/4, 0)`` of a cubic cell of 7 bohr: up on the x axis, down on the
    y axis. The quarter turn about z swaps the two moments: a swap whose rotation no operation that preserves each
    moment has, so it reduces the 3 x 3 x 3 Gamma mesh (6 points, not 8). Twelve grid nodes a side carry the turn."""
    atoms = Atoms(f"{element}4", cell=[3.7042] * 3, pbc=True,
                  scaled_positions=[[0.25, 0, 0], [-0.25, 0, 0], [0, 0.25, 0], [0, -0.25, 0]])
    atoms.set_initial_magnetic_moments([0.8, 0.8, -0.8, -0.8])
    atoms.calc = calculator(symmetry, (3, 3, 3), 0.31, **options)
    return atoms


@pytest.fixture(scope="module")
def plaquette_run(tmp_path_factory):
    """One run of the plaquette (the swap reduces its mesh): its log and the snapshot of its crystal."""
    folder = tmp_path_factory.mktemp("plaquette")
    atoms = plaquette(True, txt=str(folder / "plaquette.txt"), save_crystal=str(folder / "plaquette.json"))
    atoms.get_potential_energy()
    return atoms, folder


def test_a_swap_that_reduces_the_mesh_is_kept_and_every_reader_sees_it(plaquette_run):
    """16 operations (8 exchanging the channels) and 6 points: the log, ``symmetry()`` and ``irreducible_zone()`` all
    name that group, a per-spin readout is refused (the weights of a flipped star serve spin-summed quantities only)
    and the spin-summed ones still work."""
    from mandacaru.utils import parse_output

    atoms, folder = plaquette_run
    assert operations(atoms) == 16 and kpoints(atoms) == 6
    symmetry = parse_output(str(folder / "plaquette.txt"))["symmetry"]
    assert symmetry["kmesh_symmetry"].endswith("; 8 of the kept operations exchange the spin channels")
    assert symmetry["magnetic_operations"] == "16 unitary (8 exchanging the spin channels), 0 anti-unitary"
    view = atoms.calc.symmetry()
    assert view.n_unitary == 16
    assert len(atoms.calc.irreducible_zone().kpoints) == 6
    with pytest.raises(NotImplementedError, match="spin-summed"):
        atoms.calc.get_eigenvalues(kpt=0, spin=0)
    with pytest.raises(NotImplementedError, match="spin-summed"):
        atoms.calc.get_occupation_numbers(kpt=0, spin=1)
    assert atoms.calc.get_number_of_spins() == 2
    assert len(atoms.calc.get_k_point_weights()) == 6 and abs(sum(atoms.calc.get_k_point_weights()) - 1) < 1e-12
    assert abs(atoms.calc.results["magmom"]) < 1e-6
    up, down = atoms.calc.result.num_particles
    assert (up, down) == pytest.approx((2.0, 2.0), abs=1e-6)


def test_the_views_of_a_calculator_that_has_not_run_follow_the_rule_the_setup_uses():
    """Before a run there is no crystal to ask: the views apply the setup's rule to the calculator's functional,
    ``hubbard_u`` and ``kpts``. The plaquette's swap reduces its mesh (16 operations, 6 points); the same plaquette of
    Ni with DFT+U cannot average with the exchange, so it keeps the 8 operations that preserve each moment."""
    flipping = plaquette(True)
    assert flipping.calc.symmetry().n_unitary == 16
    assert len(flipping.calc.irreducible_zone().kpoints) == 6
    nickel = plaquette(True, element="Ni", hubbard_u={"Ni": {"l": "d", "U": 6.0}})
    plain = plaquette(True, element="Ni")
    assert (plain.calc.symmetry().n_unitary, nickel.calc.symmetry().n_unitary) == (16, 8)
    assert len(nickel.calc.irreducible_zone().kpoints) == 8


def test_the_crystal_answers_the_views_only_for_the_atoms_it_was_built_from(plaquette_run, monkeypatch):
    """The plaquette's crystal averages with the swap. Atoms put in the calculator's place after the run are another
    structure, so the views apply the setup's rule to them: the H pair's swap is a translation that lists no point
    fewer, so it keeps its 48 operations and 4 points (the plaquette's crystal would have said 96)."""
    atoms, _ = plaquette_run
    calculation = atoms.calc
    assert calculation.symmetry().n_unitary == 16
    pair = Atoms("H2", cell=[3.44] * 3, pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]])
    pair.set_initial_magnetic_moments([0.8, -0.8])
    monkeypatch.setattr(calculation, "atoms", pair)
    assert calculation.symmetry().n_unitary == 48
    assert len(calculation.irreducible_zone().kpoints) == 4


def test_a_crystal_loaded_from_a_snapshot_logs_the_group_it_averages_with(plaquette_run):
    """The loaded crystal has no setup, so no record of the request, but it averages with the same 8 exchanging
    operations and the ``[SYMMETRY]`` block names them (it once detected without them and said 8 operations)."""
    from mandacaru.utils import parse_output

    atoms, folder = plaquette_run
    loaded_log = str(folder / "loaded.txt")
    reloaded = plaquette(True, txt=loaded_log, load_crystal=str(folder / "plaquette.json"))
    assert reloaded.get_potential_energy() == pytest.approx(atoms.get_potential_energy(), abs=1e-7)
    symmetry = parse_output(loaded_log)["symmetry"]
    assert symmetry["kmesh_symmetry"] == (
        "not recorded (the crystal carries no setup); 8 of the kept operations exchange the spin channels")
    assert symmetry["magnetic_operations"] == "16 unitary (8 exchanging the spin channels), 0 anti-unitary"


def test_symmetry_takes_true_false_or_time_reversal():
    with pytest.raises(TypeError, match="symmetry must be True, False or 'time_reversal'"):
        calculator("tr", (1, 1, 1), 0.5)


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




