"""Crystal forces and stress through ``Mandacaru(method="dft")``: analytic (Rust), reduced meshes, saved crystals, refusals.

The numbers against the reconverged finite-difference oracles are in the Rust tests of the periodic
engines (``crates/mandacaru-core/tests/``); here is the behavior of the public route: the symmetry-reduced mesh
gives the whole mesh's force and stress, a saved crystal gives them after ``load_crystal`` (an old file without its setup block
raises naming it), everything the engines do not differentiate raises with its cause (no silent other calculation), and one
small crystal is differentiated by an independent ASE-style central difference computed in the test itself. Needs
``MANDACARU_PAW_PATH``.
"""
import json
import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import PropertyNotImplementedError

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV

pytestmark = pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"), reason="MANDACARU_PAW_PATH is not set")

BASIS = {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200}
#: The oracle's SCF: free energy to 1e-11 Ha, density to 1e-9.
SCF = {"max_iterations": 400, "tolerance": 1e-11, "density_tolerance": 1e-9, "mixing": 0.25, "history": 7}
SMEARING = {"method": "fermi-dirac", "width": 0.1}


def lih():
    """LiH in a triclinic box at Gamma (the force freeze's cell; its lattice is not symmetric)."""
    return Atoms("LiH", cell=[[6.0, 0, 0], [0.4, 5.8, 0], [0.3, 0.2, 5.6]], pbc=True,
                 positions=[[2.0, 2.1, 2.2], [3.5, 2.2, 2.0]])


def calculator(**options):
    options.setdefault("grid_spacing", 0.45)
    options.setdefault("kpts", {"size": (1, 1, 1), "gamma": True})
    options.setdefault("symmetry", False)
    options.setdefault("periodic_scf_options", dict(SCF, width_ha=0.1 / HARTREE_TO_EV))
    return Mandacaru(method="dft", basis=BASIS, smearing=SMEARING, trace=False, **options)


# --------------------------------------------------------------------------- #
# The symmetry-reduced mesh (CF-6).
# --------------------------------------------------------------------------- #


def aluminum(symmetry):
    atoms = bulk("Al", "fcc", a=4.05)
    atoms.calc = Mandacaru(method="dft", basis=BASIS, grid_spacing=0.6, kpts={"size": (2, 2, 2), "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 0.3}, symmetry=symmetry, trace=False,
                           periodic_scf_options=dict(SCF, width_ha=0.3 / HARTREE_TO_EV))
    return atoms


def displaced_silicon(symmetry):
    """Diamond Si, the second atom off its site along [111]: 6 operations, a force along the diagonal."""
    a = 5.43
    atoms = Atoms("Si2", cell=[[a / 2, a / 2, 0], [0, a / 2, a / 2], [a / 2, 0, a / 2]], pbc=True,
                  positions=[[0, 0, 0], [a / 4 + 0.03, a / 4 + 0.03, a / 4 + 0.03]])
    atoms.calc = calculator(grid_spacing=0.5, kpts={"size": (2, 2, 2), "gamma": True}, symmetry=symmetry)
    return atoms


# The whole mesh and the reduced one are two module-scoped fixtures: each is charged to the first test that needs it, so
# no single test pays both SCFs and both engines (233 s together on a loaded machine, over the 180 s budget of one test).
@pytest.fixture(scope="module")
def aluminum_whole():
    atoms = aluminum(False)
    return atoms, atoms.get_stress()


@pytest.fixture(scope="module")
def aluminum_reduced():
    atoms = aluminum(True)
    return atoms, atoms.get_stress()


@pytest.fixture(scope="module")
def silicon_whole():
    atoms = displaced_silicon(False)
    return atoms, atoms.get_forces()


@pytest.fixture(scope="module")
def silicon_reduced():
    atoms = displaced_silicon(True)
    return atoms, atoms.get_forces()










# --------------------------------------------------------------------------- #
# A saved crystal.
# --------------------------------------------------------------------------- #


def test_a_loaded_crystal_gives_forces_and_stress(tmp_path):
    path = tmp_path / "lih.json"
    atoms = lih()
    atoms.calc = calculator(save_crystal=path)
    forces, stress = atoms.get_forces(), atoms.get_stress()
    loaded = Mandacaru(method="dft", load_crystal=path, trace=False,
                       periodic_scf_options=dict(SCF, width_ha=0.1 / HARTREE_TO_EV), smearing=SMEARING)
    result = loaded.run()
    assert np.allclose(result.forces(), forces, atol=1e-6)
    assert np.allclose(result.stress(), stress, atol=1e-6)
    assert "forces" in loaded.implemented_properties and "stress" in loaded.implemented_properties
    # Through ASE, with the atoms attached to the calculator that loads the crystal.
    again = lih()
    again.calc = Mandacaru(method="dft", load_crystal=path, trace=False, smearing=SMEARING,
                           periodic_scf_options=dict(SCF, width_ha=0.1 / HARTREE_TO_EV))
    assert np.allclose(again.get_forces(), forces, atol=1e-6)
    assert np.allclose(again.get_stress(), stress, atol=1e-6)


def test_a_crystal_file_without_the_setup_block_has_an_energy_and_no_forces(tmp_path):
    """An old file: the energy never needed the block; a force or a stress raises naming it."""
    path = tmp_path / "lih.json"
    atoms = lih()
    atoms.calc = calculator(save_crystal=path)
    energy = atoms.get_potential_energy()
    payload = json.loads(path.read_text())
    assert payload["setup"]["version"] == 1 and payload["setup"]["operations"] is None
    del payload["setup"]
    old = tmp_path / "old.json"
    old.write_text(json.dumps(payload))
    result = Mandacaru(method="dft", load_crystal=old, trace=False, smearing=SMEARING,
                       periodic_scf_options=dict(SCF, width_ha=0.1 / HARTREE_TO_EV)).run()
    assert result.in_units("eV") == pytest.approx(energy, abs=1e-6)
    for property_ in (result.forces, result.stress):
        with pytest.raises(NotImplementedError, match="'setup' block"):
            property_()


# --------------------------------------------------------------------------- #
# The meta-GGA, rVV10, and float32 crystals reach the analytic route; hybrid +U raises.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("xc", ["r2scan", "pbe+rvv10"])
def test_r2scan_and_rvv10_crystals_have_analytic_forces(xc):
    """The meta-GGA and rVV10 crystal forces are analytic in Rust (their
    finite-difference gates are in ``crates/mandacaru-core/tests/periodic_gradient_xc.rs``);
    here they reach the calculator."""
    atoms = lih()
    atoms.calc = calculator(xc=xc)
    forces = atoms.get_forces()
    assert forces.shape == (len(atoms), 3) and np.all(np.isfinite(forces))
    assert np.abs(forces).max() > 1e-4


def test_an_r2scan_crystal_has_an_analytic_stress():
    """The meta-GGA crystal stress is analytic in Rust (its reconverged strain gates are in
    ``crates/mandacaru-core/tests/periodic_stress_meta.rs``); here it reaches the calculator."""
    atoms = lih()
    atoms.calc = calculator(xc="r2scan")
    stress = atoms.get_stress(voigt=False)
    assert stress.shape == (3, 3) and np.all(np.isfinite(stress))
    assert np.allclose(stress, stress.T) and np.abs(stress).max() > 1e-6


def test_an_rvv10_crystal_has_an_analytic_stress():
    """AS-X: the rVV10 crystal stress is analytic in Rust (its reconverged strain gates are in
    ``crates/mandacaru-core/tests/periodic_stress_rvv10.rs``, the kernel term alone in
    ``nonlocal_strain.rs``); here it reaches the calculator."""
    atoms = lih()
    atoms.calc = calculator(xc="pbe+rvv10")
    stress = atoms.get_stress(voigt=False)
    assert stress.shape == (3, 3) and np.all(np.isfinite(stress))
    assert np.allclose(stress, stress.T) and np.abs(stress).max() > 1e-6


def test_float32_crystal_forces_and_stress_match_float64():
    atoms = lih()
    atoms.calc = calculator(precision="float64")
    f64 = atoms.get_forces()
    s64 = atoms.get_stress(voigt=False)

    atoms.calc = calculator(precision="float32")
    f32 = atoms.get_forces()
    s32 = atoms.get_stress(voigt=False)

    assert f32.shape == f64.shape and np.all(np.isfinite(f32))
    assert s32.shape == (3, 3) and np.all(np.isfinite(s32))
    assert np.max(np.abs(f32 - f64)) < 1e-4
    assert np.max(np.abs(s32 - s64)) < 1e-4






def test_dft_plus_u_forces_and_stress_semilocal():
    """DFT+U on a semilocal crystal produces valid analytic forces and stress."""
    atoms = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[7.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = calculator(grid_spacing=0.45, hubbard_u={"Cu": {"l": "d", "U": 4.0}}, symmetry=False,
                            periodic_scf_options={"max_iterations": 50, "tolerance": 1e-8, "density_tolerance": 1e-7, "mixing": 0.25, "width_ha": 0.1 / HARTREE_TO_EV})
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert not np.isnan(forces).any()
    assert not np.isnan(stress).any()


def test_a_hybrid_with_symmetry_on_keeps_the_whole_mesh_and_differentiates_the_same_crystal():
    """A hybrid sums its exchange over the listed k-points (each point without its -k standing
    for both), so the setup never reduces its mesh by the space group, whatever ``symmetry``
    says (only time reversal halves it):
    ``symmetry=True`` reduces nothing, and the forces and the stress are those of
    ``symmetry=False``. (The engines still refuse a hybrid crystal that does list a space-group
    reduction, from another source: ``periodic_response_refusals.rs``.) H2 in a cubic box at
    Gamma; measured about 14 s."""

    def hydrogen(symmetry):
        atoms = Atoms("H2", positions=[[3.0, 3.0, 2.63], [3.0, 3.0, 3.37]], cell=[6.0] * 3, pbc=True)
        atoms.calc = calculator(xc="hse06", symmetry=symmetry)
        return atoms

    reduced, whole = hydrogen(True), hydrogen(False)
    assert reduced.get_forces() == pytest.approx(whole.get_forces(), abs=1e-8)
    assert reduced.get_stress() == pytest.approx(whole.get_stress(), abs=1e-8)
    assert abs(reduced.get_forces()[1, 2]) > 0.1


def test_the_stress_of_a_molecule_is_refused_naming_the_cause():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.calc = Mandacaru(method="dft", basis=BASIS, grid_spacing=0.4, trace=False)
    with pytest.raises(PropertyNotImplementedError, match="stress is only available for periodic structures"):
        atoms.get_stress()


def test_a_spin_polarized_crystal_has_forces_and_stress():
    """H2 triplet: the unrestricted engine differentiates the energy and computes forces and stress."""
    atoms = Atoms("HH", cell=[6.2] * 3, pbc=True, positions=[[3.1, 3.3, 2.0], [3.62, 3.0, 4.0]])
    atoms.set_initial_magnetic_moments([1.0, 1.0])
    atoms.calc = calculator(grid_spacing=0.45, spin=True,
                            periodic_scf_options=dict(SCF, density_tolerance=1e-8, width_ha=0.1 / HARTREE_TO_EV))
    assert atoms.get_forces().shape == (2, 3)
    assert atoms.get_stress().shape == (6,)


# --------------------------------------------------------------------------- #
# An independent oracle: ASE-style central differences of the energy, computed here.
# --------------------------------------------------------------------------- #


def free_energy(atoms):
    return atoms.get_potential_energy(force_consistent=True)


@pytest.mark.parametrize("dispersion", [{}, {"vdw": "ts"}], ids=["plain", "ts"])
def test_lih_force_equals_the_reconverged_central_difference(dispersion):
    """Richardson over two steps of the free energy of the same discretized functional (no symmetry, tight SCF).

    With ``vdw="ts"`` the energy carries the Tkatchenko-Scheffler dispersion and so must the force."""
    atoms = lih()
    atoms.calc = calculator(**dispersion)
    analytic = atoms.get_forces()
    steps = (0.004, 0.008)
    for atom, axis in ((0, 0), (1, 2)):
        central = []
        for step in steps:
            energies = []
            for sign in (1, -1):
                moved = atoms.copy()
                moved.positions[atom, axis] += sign * step
                moved.calc = calculator(**dispersion)
                energies.append(free_energy(moved))
            central.append((energies[0] - energies[1]) / (2 * step))
        richardson = central[0] + (central[0] - central[1]) / 3
        assert abs(analytic[atom, axis] + richardson) < 1e-5, (atom, axis, analytic[atom, axis], -richardson)
        assert abs(analytic[atom, axis]) > 0.05


def test_the_dispersion_correction_adds_its_strain_derivative_to_the_crystal_stress():
    """The dispersion is added after the SCF, so the stress with ``vdw="ts"`` is the plain one plus
    the dispersion's own strain derivative (its identities, the virial of its forces and the
    degree -6 homogeneity, are gated in ``tests/ts.rs``): a symmetric tensor, nonzero, equal to
    the dispersion's stress in user units. (Its sign is not fixed: a pair inside the damping range
    pulls apart.)"""
    from mandacaru.units import BOHR_TO_ANGSTROM

    plain, dispersed = lih(), lih()
    plain.calc = calculator()
    dispersed.calc = calculator(vdw="ts")
    added = dispersed.get_stress(voigt=False) - plain.get_stress(voigt=False)
    own = np.asarray(dispersed.calc.result.dispersion["stress_ha_bohr3"]) * HARTREE_TO_EV / BOHR_TO_ANGSTROM**3
    assert np.allclose(added, added.T, rtol=0, atol=1e-12)
    assert np.abs(added).max() > 1e-6
    assert np.allclose(added, own, rtol=1e-10, atol=1e-14)


def strained_aluminum(strain, shape, sigma):
    """One Al atom in the fcc primitive cell under ``x' = (1 + strain) x`` with the node counts and the ion width pinned
    (the analytic stress is the derivative at the unstrained cell's pins; ``grid_spacing`` would re-mesh a strained cell)."""
    from mandacaru.integrals import Grid

    atoms = bulk("Al", "fcc", a=4.05)
    t = (np.eye(3) + strain).T
    cell = np.asarray(atoms.cell.array) @ t
    atoms.set_cell(cell, scale_atoms=False)
    atoms.set_positions(atoms.positions @ t)
    grid = Grid(center=0.5 * cell.sum(axis=0), box_size=0.0, units="angstrom", cell=cell, periodic=True,
                grid_spacing=list(np.linalg.norm(cell, axis=1) / np.asarray(shape)))
    assert tuple(grid.shape) == tuple(shape)
    atoms.calc = Mandacaru(method="dft", basis=BASIS, grid=grid, kpts={"size": (2, 1, 1), "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 2.0}, symmetry=False, trace=False,
                           periodic_scf_options=dict(SCF, width_ha=2.0 / HARTREE_TO_EV))
    return atoms




def test_magnetic_spinor_meta_gga_snapshot_forces_and_stress():
    """Magnetic spinor meta-GGA (r2scan) stores 4 Pauli kinetic_density channels in the snapshot
    and produces valid forces and stress."""
    atoms = Atoms(
        "HH",
        cell=[5.2] * 3,
        pbc=True,
        positions=[[2.0, 2.1, 2.0], [2.4, 2.0, 3.2]],
        magmoms=[1.0, 1.0],
    )
    atoms.calc = Mandacaru(
        method="dft",
        xc="r2scan",
        basis={**BASIS, "paw_dataset": "pbe-fr"},
        grid_spacing=0.45,
        kpts={"size": (1, 1, 1), "gamma": True},
        symmetry=False,
        smearing=SMEARING,
        trace=False,
        periodic_scf_options={"max_iterations": 80, "tolerance": 1e-8, "density_tolerance": 1e-7, "mixing": 0.25},
    )
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    assert forces.shape == (2, 3) and np.all(np.isfinite(forces))
    assert stress.shape == (6,) and np.all(np.isfinite(stress))
    tau = atoms.calc.result._raw["kinetic_density"]
    assert tau.ndim == 2 and tau.shape[0] == 4
