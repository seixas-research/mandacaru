"""Crystal forces and stress through ``Mandacaru(method="dft")``: analytic (Rust), saved crystals, refusals.

The numbers against the reconverged finite-difference oracles are in the Rust tests of the periodic
engines (``crates/mandacaru-core/tests/``); here is the behavior of the public route: a saved crystal gives
forces and stress after ``load_crystal`` (an old file without its setup block raises naming it), and everything
the engines do not differentiate raises with its cause (no silent other calculation). Needs
``MANDACARU_PAW_PATH``.
"""
import json
import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV

pytestmark = pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"), reason="MANDACARU_PAW_PATH is not set")

BASIS = {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200}
#: The SCF of the LiH crystal: free energy to 1e-11 Ha, density to 1e-9.
SCF = {"max_iterations": 400, "tolerance": 1e-11, "density_tolerance": 1e-9, "mixing": 0.25, "history": 7}
SMEARING = {"method": "fermi-dirac", "width": 0.1}


def lih():
    """LiH in a triclinic box at Gamma (the force freeze's cell; its lattice is not symmetric)."""
    return Atoms("LiH", cell=[[6.0, 0, 0], [0.4, 5.8, 0], [0.3, 0.2, 5.6]], pbc=True,
                 positions=[[2.0, 2.1, 2.2], [3.5, 2.2, 2.0]])


def calculator(**options):
    options.setdefault("grid_spacing", 0.55)
    options.setdefault("kpts", {"size": (1, 1, 1), "gamma": True})
    options.setdefault("symmetry", False)
    options.setdefault("periodic_scf_options", dict(SCF, width_ha=0.1 / HARTREE_TO_EV))
    return Mandacaru(method="dft", basis=BASIS, smearing=SMEARING, trace=False, **options)


@pytest.fixture(scope="module")
def saved_lih(tmp_path_factory):
    """The LiH crystal solved once, saved, with its energy, forces and stress."""
    path = tmp_path_factory.mktemp("lih") / "lih.json"
    atoms = lih()
    atoms.calc = calculator(save_crystal=path)
    return path, atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(voigt=False)


# --------------------------------------------------------------------------- #
# A saved crystal.
# --------------------------------------------------------------------------- #


def test_a_loaded_crystal_gives_forces_and_stress(saved_lih):
    path, _energy, forces, stress = saved_lih
    # Through ASE, with the atoms attached to the calculator that loads the crystal.
    again = lih()
    again.calc = Mandacaru(method="dft", load_crystal=path, trace=False, smearing=SMEARING,
                           periodic_scf_options=dict(SCF, width_ha=0.1 / HARTREE_TO_EV))
    assert np.allclose(again.get_forces(), forces, atol=1e-6)
    assert np.allclose(again.get_stress(voigt=False), stress, atol=1e-6)
    assert "forces" in again.calc.implemented_properties and "stress" in again.calc.implemented_properties


def test_a_crystal_file_without_the_setup_block_has_an_energy_and_no_forces(saved_lih, tmp_path):
    """An old file: it has an energy, a force or a stress raises naming the block.

    Without the block the crystal has no dataset files to rebuild the spheres from, so its sphere
    Hartree and exchange-correlation stay at the datasets' linearization (reported in the
    result): the energy is the saved one less the exact-sphere remainder (0.28 meV on this
    LiH cell, which the exact terms lower), no more."""
    path, energy, _forces, _stress = saved_lih
    payload = json.loads(path.read_text())
    assert payload["setup"]["version"] == 1 and payload["setup"]["operations"] is None
    del payload["setup"]
    old = tmp_path / "old.json"
    old.write_text(json.dumps(payload))
    result = Mandacaru(method="dft", load_crystal=old, trace=False, smearing=SMEARING,
                       periodic_scf_options=dict(SCF, width_ha=0.1 / HARTREE_TO_EV)).run()
    assert result.periodic.sphere_linearization is not None
    assert "no setup block" in result.periodic.sphere_linearization
    assert energy - 1e-3 < result.in_units("eV") < energy + 1e-3
    assert result.in_units("eV") != pytest.approx(energy, abs=1e-6)
    for property_ in (result.forces, result.stress):
        with pytest.raises(NotImplementedError, match="'setup' block"):
            property_()


# --------------------------------------------------------------------------- #
# The meta-GGA, rVV10, and float32 crystals reach the analytic route; hybrid +U raises.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("xc", ["r2scan", "pbe+rvv10"])
def test_r2scan_and_rvv10_crystals_have_analytic_forces_and_stress(xc):
    """The meta-GGA and rVV10 crystal forces and stress are analytic in Rust (their
    reconverged gates are in ``crates/mandacaru-core/tests/periodic_gradient_xc.rs``,
    ``periodic_stress_meta.rs``, ``periodic_stress_rvv10.rs`` and ``nonlocal_strain.rs``);
    here they reach the calculator."""
    atoms = lih()
    atoms.calc = calculator(xc=xc)
    forces = atoms.get_forces()
    assert forces.shape == (len(atoms), 3) and np.all(np.isfinite(forces))
    assert np.abs(forces).max() > 1e-4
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

    # The engine's arrays leave in the run's precision; ASE widens them.
    engine = atoms.calc.result.periodic
    assert engine.forces().dtype == engine.stress()["sigma"].dtype == np.float32
    assert f32.shape == f64.shape and np.all(np.isfinite(f32))
    assert s32.shape == (3, 3) and np.all(np.isfinite(s32))
    # The overlap, kinetic and projection blocks of a float32 crystal are formed in float32; the
    # forces then differ from float64 by 1.5e-3 eV/A (9e-4 of |F|, 3e-5 Ha/Bohr; the Rust gate of
    # the same case is 1e-4 Ha/Bohr = 5.1e-3 eV/A). Gate 3e-3 eV/A (was 1e-4).
    assert np.max(np.abs(f32 - f64)) < 3e-3
    assert np.max(np.abs(s32 - s64)) < 1e-4


def test_dft_plus_u_forces_and_stress_semilocal():
    """DFT+U on a semilocal crystal produces valid analytic forces and stress (H 1s shell: the
    route does not depend on the element; the Cu 3d crystal is gated in Rust,
    ``periodic_hubbard_crystal_forces_and_stress.rs``)."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]], cell=[5.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = calculator(grid_spacing=0.7, hubbard_u={"H": {"l": "s", "U": 2.0}}, symmetry=False,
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
    Gamma."""

    def hydrogen(symmetry):
        atoms = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0] * 3, pbc=True)
        atoms.calc = calculator(xc="hse06", symmetry=symmetry, grid_spacing=0.7)
        return atoms

    reduced, whole = hydrogen(True), hydrogen(False)
    forces = reduced.get_forces()
    assert forces == pytest.approx(whole.get_forces(), abs=1e-8)
    assert reduced.get_stress() == pytest.approx(whole.get_stress(), abs=1e-8)
    assert abs(forces[1, 2]) > 0.1


def test_the_stress_of_a_molecule_is_refused_naming_the_cause():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.calc = Mandacaru(method="dft", basis=BASIS, grid_spacing=0.4, trace=False)
    with pytest.raises(PropertyNotImplementedError, match="stress is only available for periodic structures"):
        atoms.get_stress()


def test_a_spin_polarized_crystal_has_forces_and_stress():
    """H2 triplet: the unrestricted engine differentiates the energy and computes forces and stress."""
    atoms = Atoms("HH", cell=[6.2] * 3, pbc=True, positions=[[3.1, 3.3, 2.0], [3.62, 3.0, 4.0]])
    atoms.set_initial_magnetic_moments([1.0, 1.0])
    atoms.calc = calculator(grid_spacing=0.55, spin=True,
                            periodic_scf_options=dict(SCF, density_tolerance=1e-8, width_ha=0.1 / HARTREE_TO_EV))
    assert atoms.get_forces().shape == (2, 3)
    assert atoms.get_stress().shape == (6,)


def test_the_dispersion_correction_adds_its_derivatives_to_the_crystal_force_and_stress(saved_lih):
    """With ``vdw="ts"`` the energy carries the Tkatchenko-Scheffler dispersion, added after the
    SCF, so the force and the stress are the plain ones plus the dispersion's own (the numbers the
    result reports; its identities, the virial of its forces and the degree -6 homogeneity, are
    gated in ``tests/ts.rs``). On the triclinic LiH crystal the plain forces are real (> 0.05
    eV/A); the added stress is a symmetric, nonzero tensor, equal to the dispersion's in user
    units (its sign is not fixed: a pair inside the damping range pulls apart)."""
    from mandacaru.units import BOHR_TO_ANGSTROM

    _path, _energy, base, plain_stress = saved_lih
    dispersed = lih()
    dispersed.calc = calculator(vdw="ts")
    assert np.abs(base).max() > 0.05
    forces = dispersed.get_forces()
    own = np.asarray(dispersed.calc.result.dispersion["forces_ev_angstrom"])
    assert np.abs(own).max() > 1e-6
    assert np.allclose(forces - base, own, atol=1e-6)
    added = dispersed.get_stress(voigt=False) - plain_stress
    own = np.asarray(dispersed.calc.result.dispersion["stress_ha_bohr3"]) * HARTREE_TO_EV / BOHR_TO_ANGSTROM**3
    assert np.allclose(added, added.T, rtol=0, atol=1e-12)
    assert np.abs(added).max() > 1e-6
    assert np.allclose(added, own, rtol=1e-10, atol=1e-14)


def test_magnetic_spinor_meta_gga_snapshot_forces_and_stress():
    """Magnetic spinor meta-GGA (r2scan) stores 4 Pauli kinetic_density channels in the snapshot
    and produces valid forces and stress."""
    atoms = Atoms(
        "HH",
        cell=[4.6] * 3,
        pbc=True,
        positions=[[1.8, 1.9, 1.8], [2.2, 1.8, 2.9]],
        magmoms=[1.0, 1.0],
    )
    atoms.calc = Mandacaru(
        method="dft",
        xc="r2scan",
        basis={**BASIS, "paw_dataset": "pbe-fr"},
        grid_spacing=0.75,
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
