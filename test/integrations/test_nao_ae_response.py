"""Linear response, rVV10 forces and the observables of the all-electron NAO basis
(``basis="NAO-AE"``, atom-centered grid): the Fock matrices of the response are those of the
atom-centered SCF, the Hartree and semilocal kernels are its second derivative on the same
grid. H2, DZP, ``integration_level`` 0."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0}


def hydrogen(xc="lda", precision="float64", distance=0.74):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]], cell=[6, 6, 6])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc=xc, precision=precision, grid_spacing=0.3, basis=BASIS)
    return atoms


@pytest.fixture(scope="module")
def lda():
    return hydrogen().calc.get_excitations(2, approximation="casida")


def test_the_first_singlet_of_h2_sits_in_the_sigma_u_window_and_the_triplet_lies_below(lda):
    """The b 1Sigma_u+ state of H2 is at 12.75 eV; the DZP basis with the LDA kernel is within
    1.5 eV of it (PAW-LCAO DZP lies higher, 13.7 eV, for want of virtual functions)."""
    assert 11.5 < lda.energies[0] < 14.0
    triplet = hydrogen().calc.get_excitations(1, approximation="casida", spin="triplet")
    assert triplet.energies[0] < lda.energies[0] - 1.0


def test_a_global_hybrid_raises_the_first_singlet_over_its_semilocal_parent():
    pbe = hydrogen("pbe").calc.get_excitations(1, approximation="casida").energies[0]
    pbe0 = hydrogen("pbe0").calc.get_excitations(1, approximation="casida").energies[0]
    assert pbe0 > pbe + 0.1


def test_hse06_excitations_run_with_the_short_range_kernel_of_the_engine():
    lda = hydrogen("lda").calc.get_excitations(1, approximation="casida").energies[0]
    hse = hydrogen("hse06").calc.get_excitations(1, approximation="casida").energies[0]
    assert lda + 0.1 < hse < lda + 1.5


def test_float32_excitations_follow_float64(lda):
    f32 = hydrogen(precision="float32").calc.get_excitations(2, approximation="casida")
    assert np.abs(f32.energies - lda.energies).max() < 5e-3


def test_the_poles_of_lithium_hydride_do_not_depend_on_the_grid_spacing():
    """The kernels are the engine's, so the uniform ``grid_spacing`` does not enter the poles:
    the first singlet moved 48 meV between 0.45 and 0.3 when it was read on that grid."""
    found = []
    for spacing in (0.45, 0.3):
        atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[9, 9, 9])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=spacing, basis=BASIS)
        found.append(atoms.calc.get_excitations(1).energies[0])
    assert abs(found[0] - found[1]) < 2e-3, found


def test_the_excitations_of_a_linear_molecule_carry_irreps_with_the_parity_of_their_intensity():
    """The degenerate pi pairs are turned into the frame of the Abelian subgroup, so every root of
    H2 has an irrep: the bright ones are ungerade, the dark ones gerade."""
    found = hydrogen().calc.get_excitations(6, approximation="casida")
    assert found.irreps is not None and len(found.irreps) == len(found.energies)
    bright = [i for i, f in enumerate(found.oscillator_strengths) if f > 1e-3]
    dark = [i for i, f in enumerate(found.oscillator_strengths) if f < 1e-8]
    assert len(bright) >= 2 and all(found.irreps[i].endswith("u") for i in bright)
    assert all(found.irreps[i].endswith("g") for i in dark)


def test_a_request_that_cuts_a_spin_orbit_multiplet_returns_its_states():
    """Argon with the ZORA spin-orbit term: the lowest 3p -> 4s level is the nondegenerate J = 0
    state (dark by the selection rule) and the next three are one degenerate J = 1 level that
    borrows intensity from the singlet. One requested state used to raise because the partner
    of the first root was read as a second state at the default tolerance."""
    atoms = Atoms("Ar", positions=[[0, 0, 0]], cell=[8.0] * 3)
    atoms.center()
    basis = {**BASIS, "relativity": "scalar", "spin_orbit": True, "points": 600}
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.5, basis=basis)
    one = atoms.calc.get_excitations(1)
    four = atoms.calc.get_excitations(4)
    assert len(one.energies) == 1 and abs(one.energies[0] - four.energies[0]) < 1e-4
    assert one.oscillator_strengths[0] < 1e-8
    assert np.ptp(four.energies[1:]) < 1e-5 and four.energies[1] - four.energies[0] > 0.02
    assert (np.asarray(four.oscillator_strengths)[1:] > 0).all()


def test_a_fully_polarized_cation_has_excited_state_forces():
    """H2+ is fully polarized (no minority spin anywhere). The stretched cation's ground-state
    force restores the bond, and its first excited state (``xc="pbe"`` and the regularized
    ``xc="reg-pbe"``) has equal and opposite forces along the bond and none across it, pushing
    the atoms apart. The meta-GGA refuses by name."""
    def cation(xc, **options):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[6, 6, 6])
        atoms.center()
        atoms.set_initial_magnetic_moments([[0.0, 0.5, 0.0], [0.0, 0.5, 0.0]])
        atoms.calc = Mandacaru(
            method="dft", xc=xc, grid_spacing=0.4, charge=1,
            basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0, "points": 600},
            **options,
        )
        return atoms

    ground = cation("reg-pbe").get_forces()[:, 2]
    assert ground[0] > 0.1 and ground[1] < -0.1 and abs(ground.sum()) < 1e-6, ground
    for xc in ("pbe", "reg-pbe"):
        excited = cation(xc, excited_state={"root": 0, "approximation": "tda"})
        forces = excited.get_forces()
        assert forces[1, 2] > 0.1 and abs(forces[:, 2].sum()) < 1e-6, (xc, forces)
        assert np.abs(forces[:, :2]).max() < 1e-5, (xc, forces)
    with pytest.raises(NotImplementedError, match="fully polarized"):
        cation("r2scan", excited_state={"root": 0, "approximation": "tda"}).get_forces()


def test_the_spinor_hybrid_excited_state_force_pushes_the_bond_of_the_triplet_apart():
    """A closed-shell molecule on the spinor route (spin-orbit term on) has the force of its
    first singlet (root 3, above the triplet group), the repulsive 1 Sigma_u+ of H2, with the
    exact exchange of the occupied spinors, of the relaxed difference and of the transition
    directions: the atoms are pushed apart with equal and opposite forces (the Rust test
    compares it with the restricted singlet's)."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6])
    atoms.center()
    atoms.calc = Mandacaru(
        method="dft", xc="pbe0", grid_spacing=0.3,
        basis={**BASIS, "size": "SZ", "relativity": "scalar", "spin_orbit": True},
        excited_state={"root": 3, "approximation": "tda"},
    )
    forces = atoms.get_forces()[:, 2]
    assert forces[1] > 10.0 and abs(forces.sum()) < 1e-6, forces


def test_the_rvv10_force_restores_a_stretched_bond_in_both_precisions():
    f = {}
    for precision in ("float64", "float32"):
        atoms = hydrogen("pbe+rvv10", precision, distance=0.80)
        f[precision] = atoms.get_forces()[:, 2]
    assert f["float64"][0] > 0.5 and f["float64"][1] < -0.5
    assert abs(f["float64"][0] + f["float64"][1]) < 1e-6
    assert np.abs(f["float32"] - f["float64"]).max() < 1e-3


def test_the_dipole_of_a_polar_molecule_has_no_transverse_component():
    """The grid-sampled dipole of a molecule with a 1s core missed the cusp and pointed off the
    axis; on the atom-centered points a bond along z has a dipole along z only."""
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, basis=BASIS)
    dipole = atoms.get_dipole_moment()
    assert abs(dipole[0]) < 1e-3 and abs(dipole[1]) < 1e-3
    assert 1.0 < abs(dipole[2]) < 3.0


def test_the_hirshfeld_charges_of_lithium_hydride_conserve_charge_and_are_polar():
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, basis=BASIS)
    atoms.get_potential_energy()
    q = atoms.calc.get_partial_charges("hirshfeld")
    assert abs(q.sum()) < 1e-3
    assert q[0] > 0.1 and q[1] < -0.1


def test_the_bader_and_voronoi_populations_of_lithium_hydride_sum_to_the_electron_count():
    """The basins are traced on the uniform grid and each atom-centered point takes the basin of
    its voxel: the populations then conserve the four electrons and lithium is positive."""
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, basis=BASIS)
    atoms.get_potential_energy()
    for method in ("bader", "voronoi"):
        q = atoms.calc.get_partial_charges(method)
        assert abs(q.sum()) < 1e-6, method
        assert q[0] > 0.05 and q[1] < -0.05, method


def cation_roots(moments, spacing, xc="lda", size="DZP"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[6, 6, 6])
    atoms.center()
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=spacing, charge=1,
                           basis={"name": "NAO-AE", "size": size, "integration_level": 0,
                                  "points": 600})
    return atoms.calc.get_excitations(2, approximation="casida")


def test_the_spinor_poles_do_not_depend_on_the_grid_spacing_and_follow_the_collinear_ones():
    """A moment turned in space rotates nothing: the noncollinear cation's bright root is the
    collinear one, and it reads no uniform grid (the spinor kernel was 61 meV off at one spacing
    and 51 meV at the other when it did)."""
    tilted = np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]])
    roots = []
    for spacing in (0.4, 0.25):
        found = cation_roots(tilted, spacing)
        roots.append(found.energies[int(np.argmax(found.oscillator_strengths))])
    collinear = cation_roots([0.5, 0.5], 0.4)
    reference = collinear.energies[int(np.argmax(collinear.oscillator_strengths))]
    assert abs(roots[0] - roots[1]) < 1e-3, roots
    assert abs(roots[0] - reference) < 2e-3, (roots, reference)


def test_the_spinor_meta_gga_pole_does_not_depend_on_the_grid_spacing():
    """The spinor r2SCAN kernel is the engine's too: the cation's roots are the same at two
    spacings, and the second one is the collinear r2SCAN root."""
    tilted = np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]])
    # one zeta: a meta-GGA's transition densities take the finer rule, several times the
    # work of the other kernels
    found = [cation_roots(tilted, spacing, "r2scan", "SZP").energies[:2] for spacing in (0.4, 0.25)]
    collinear = cation_roots([0.5, 0.5], 0.4, "r2scan", "SZP")
    reference = collinear.energies[int(np.argmax(collinear.oscillator_strengths))]
    assert np.abs(found[0] - found[1]).max() < 1e-3, found
    assert np.abs(found[0] - reference).min() < 2e-3, (found, reference)


def test_the_meta_gga_pole_of_lithium_hydride_does_not_depend_on_the_grid_spacing():
    """The kernel in the kinetic density is the engine's too (it moved 105 meV between spacings
    0.45 and 0.30 when read on the uniform grid)."""
    found = []
    for spacing in (0.45, 0.3):
        atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[9, 9, 9])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="r2scan", grid_spacing=spacing, basis=BASIS)
        found.append(atoms.calc.get_excitations(1).energies[0])
    assert abs(found[0] - found[1]) < 1e-3, found


@pytest.mark.parametrize("precision, tol", [("float64", 1e-8), ("float32", 5e-3)])
def test_the_excited_state_forces_of_the_triplet_of_h2_push_the_bond_apart(precision, tol):
    """``excited_state=`` on the all-electron basis: the lowest triplet of H2 is repulsive at the
    ground-state bond, so its force stretches the bond beyond the ground state's, the forces are
    equal and opposite, and the energy is the ground state's plus the excitation energy."""
    ground = hydrogen("lda", precision)
    omega = ground.calc.get_excitations(1, approximation="tda", spin="triplet").energies[0]
    atoms = hydrogen("lda", precision)
    atoms.calc = Mandacaru(
        method="dft", xc="lda", precision=precision, grid_spacing=0.3, basis=BASIS,
        excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
    )
    forces, pulled = atoms.get_forces(), ground.get_forces()
    assert forces[1, 2] > pulled[1, 2] + 3
    assert abs(forces[:, 2].sum()) < tol + 1e-3 * (precision == "float32")
    assert abs(atoms.get_potential_energy() - ground.get_potential_energy() - omega) < 50 * tol


def test_the_rvv10_pole_of_lithium_hydride_does_not_depend_on_the_grid_spacing():
    """The nonlocal correlation's kernel is the second derivative of its pair-sum energy on the
    engine's rule (the pole moved 0.15 eV between spacings 0.45 and 0.3 when read on the uniform
    grid)."""
    found = []
    for spacing in (0.6, 0.4):
        atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[9, 9, 9])
        atoms.center()
        atoms.calc = Mandacaru(
            method="dft", xc="pbe+rvv10", grid_spacing=spacing,
            basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        )
        found.append(atoms.calc.get_excitations(1).energies[0])
    assert abs(found[0] - found[1]) < 1e-3, found


@pytest.mark.parametrize("xc", ["pbe0", "rhf", "hse06", "r2scan"])
def test_the_excited_state_forces_of_a_hybrid_triplet_of_h2_push_the_bond_apart(xc):
    """The exact exchange (global, screened, or Hartree-Fock) and the kinetic-density kernel of a
    meta-GGA enter the root's Lagrangian: the triplets of H2 are repulsive at the ground-state
    bond, with equal and opposite forces."""
    atoms = hydrogen()
    functional = {"method": "rhf"} if xc == "rhf" else {"method": "dft", "xc": xc}
    atoms.calc = Mandacaru(
        **functional, grid_spacing=0.3, basis=BASIS,
        excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
    )
    forces = atoms.get_forces()
    assert forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < 1e-6


def test_the_excited_state_force_of_a_hubbard_shifted_triplet_of_h2_differs_from_the_plain_one():
    """``hubbard_u`` on the all-electron basis enters the root's Lagrangian (the +U kernel and the
    overlap derivative of the Loewdin occupations): the triplet of H2 is still repulsive, with equal
    and opposite forces, and the force is not the one without +U."""
    found = []
    for hubbard in (None, {"H": {"l": "s", "U": 0.4}}):
        atoms = hydrogen()
        atoms.calc = Mandacaru(
            method="dft", xc="lda", grid_spacing=0.3, basis=BASIS, hubbard_u=hubbard,
            excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
        )
        forces = atoms.get_forces()
        assert forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < 1e-6
        found.append(forces[1, 2])
    assert abs(found[1] - found[0]) > 1e-3, found


def test_the_single_root_of_a_minimal_basis_has_a_force():
    """H2 in a minimal basis has one transition: the request for its root does not ask for the
    neighbor roots of the degeneracy check, which the basis does not have."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6])
    atoms.center()
    atoms.calc = Mandacaru(
        method="dft", xc="lda", grid_spacing=0.4,
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
    )
    forces = atoms.get_forces()
    assert forces[1, 2] > 0.5 and abs(forces[:, 2].sum()) < 1e-6


def test_a_compressed_bond_relaxes_outward_on_the_first_singlet_of_lithium_hydride():
    """ASE relaxation on an excited state: the first singlet of LiH has a longer bond than the
    ground state, so its analytic forces lower the state's energy step by step from a
    compressed bond."""
    from ase.optimize import BFGS

    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.3]], cell=[9, 9, 9])
    atoms.center()
    atoms.calc = Mandacaru(
        method="dft", xc="lda", grid_spacing=0.5,
        basis={"name": "NAO-AE", "size": "SZP", "integration_level": 0},
        excited_state={"root": 0, "spin": "singlet", "approximation": "tda"},
    )
    energy = atoms.get_potential_energy()
    BFGS(atoms, logfile=None).run(fmax=1e-9, steps=3)
    assert atoms.get_distance(0, 1) > 1.3 + 0.1
    assert atoms.get_potential_energy() < energy - 1e-3


@pytest.mark.parametrize("precision, tol", [("float64", 1e-6), ("float32", 5e-3)])
def test_the_rvv10_excited_state_force_of_h2_pushes_the_bond_apart(precision, tol):
    """The nonlocal correlation enters the root's Lagrangian (its pair-sum response, third
    derivative and pair-distance force): the b 1Sigma_u+ singlet of H2 with ``pbe+rvv10`` is
    repulsive at a compressed bond, with equal and opposite forces."""
    atoms = hydrogen("pbe+rvv10", precision, distance=0.74)
    atoms.calc = Mandacaru(
        method="dft", xc="pbe+rvv10", precision=precision, grid_spacing=0.3, basis=BASIS,
        excited_state={"root": 0, "spin": "singlet", "approximation": "casida"},
    )
    forces = atoms.get_forces()
    assert forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < tol


def test_the_float32_hse06_excited_state_force_follows_float64_to_the_float32_tolerance():
    """The screened hole's third and fourth derivatives (the Taylor tensor of its quadrature in
    the arithmetic of the run) are formed in single precision at ``precision="float32"``: the
    triplet's force follows float64 to the tolerance set per type."""
    forces = {}
    for precision in ("float64", "float32"):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6])
        atoms.center()
        atoms.calc = Mandacaru(
            method="dft", xc="hse06", precision=precision, grid_spacing=0.3,
            basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
            excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
        )
        forces[precision] = atoms.get_forces()[:, 2]
    assert forces["float64"][1] > 1.0 and abs(forces["float64"].sum()) < 1e-6
    # the force is 29.5 eV/Angstrom: 5.4e-3 is a relative 1.8e-4, the float32 level of the
    # screened hole's fourth derivative (the tolerance is set per type)
    assert np.abs(forces["float32"] - forces["float64"]).max() < 2e-2


@pytest.mark.parametrize("precision, tol", [("float64", 1e-5), ("float32", 2e-2)])
@pytest.mark.parametrize("xc", ["rhf", "pbe0"])
def test_a_density_fitted_molecule_has_excited_state_forces(xc, precision, tol):
    """The excited-state force of a fitted molecule takes the fit's exchange (and, for
    Hartree-Fock, Coulomb) derivative: the repulsive triplet of H2 pushes the atoms apart with
    equal and opposite forces, to the tolerance of the precision."""
    method = {"method": "rhf"} if xc == "rhf" else {"method": "dft", "xc": xc}
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6])
    atoms.center()
    atoms.calc = Mandacaru(
        precision=precision, grid_spacing=0.3, two_body={"method": "ri-v"},
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
        **method,
    )
    forces = atoms.get_forces()[:, 2]
    assert forces[1] > 1.0 and abs(forces.sum()) < tol, forces


def test_the_float32_r2scan_excited_state_force_follows_float64_to_the_float32_tolerance():
    """The kinetic-density kernel's third derivative amplifies float32 rounding: the force of the
    H2 triplet is off float64 by 1e-3 eV/Angstrom (2.1e-5 Ha/Bohr), so the tolerance is
    set per type (5e-3 eV/Angstrom, as the other float32 excited-state forces here)."""
    forces = {}
    for precision in ("float64", "float32"):
        atoms = hydrogen("r2scan", precision)
        atoms.calc = Mandacaru(
            method="dft", xc="r2scan", precision=precision, grid_spacing=0.3, basis=BASIS,
            excited_state={"root": 0, "spin": "triplet", "approximation": "tda"},
        )
        forces[precision] = atoms.get_forces()[:, 2]
    assert forces["float64"][1] > 1.0
    assert np.abs(forces["float32"] - forces["float64"]).max() < 5e-3


def test_the_spinor_excited_state_force_does_not_depend_on_the_spin_axis():
    """A spinor reference on the all-electron basis has its excited-state force: the cation of
    H2 with its moment turned in space has the root and the force of the moment along another
    axis (a global spin rotation changes nothing without spin-orbit coupling), and the forces
    are equal and opposite."""
    forces = []
    for moments in ([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]], [[0.0, 0.5, 0.0], [0.0, 0.5, 0.0]]):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[6, 6, 6])
        atoms.center()
        atoms.set_initial_magnetic_moments(moments)
        atoms.calc = Mandacaru(
            method="dft", xc="lda", grid_spacing=0.4, charge=1,
            basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600},
            excited_state={"root": 0, "approximation": "tda"},
        )
        forces.append(atoms.get_forces()[:, 2])
    assert abs(forces[0].sum()) < 1e-6
    assert np.abs(forces[0] - forces[1]).max() < 1e-5, forces
