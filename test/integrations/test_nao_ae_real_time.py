"""Real-time propagation on the all-electron NAO basis (``basis="NAO-AE"``, atom-centered grid):
the propagation conserves the orbital norm, the dipole answers the kick along the bond, the
spectrum's tallest line sits in the sigma_u window of H2, a hybrid runs, and float32 follows
float64 to single precision. H2, DZP, ``integration_level`` 0."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru


def hydrogen(xc="lda", precision="float64"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc=xc, precision=precision, grid_spacing=0.3,
                           basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0})
    return atoms


@pytest.fixture(scope="module")
def runs():
    out = {}
    for precision in ("float64", "float32"):
        out[precision] = hydrogen(precision=precision).calc.get_real_time(
            duration=1.0, time_step=0.02, direction="z", strength=0.02)
    return out


def test_the_kick_along_the_bond_moves_the_dipole_and_keeps_the_norm(runs):
    rt = runs["float64"]
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.isfinite(rt.dipole).all()
    # Along the bond the dipole responds; across it the sigma_g ground state cannot.
    assert np.abs(rt.dipole[:, 2]).max() > 100 * np.abs(rt.dipole[:, :2]).max()


def test_the_spectrum_peaks_in_the_sigma_u_window(runs):
    energies = np.linspace(5.0, 40.0, 701)
    spectrum = runs["float64"].strength_function(energies, damping=1.0)
    assert np.all(np.isfinite(spectrum))
    assert 8.0 < energies[int(np.argmax(spectrum))] < 25.0


def test_float32_follows_float64_to_single_precision(runs):
    a, b = runs["float64"], runs["float32"]
    assert b.worst_norm_error < 1e-4
    scale = np.abs(a.dipole).max()
    assert np.abs(a.dipole - b.dipole).max() < 1e-2 * scale


def test_a_hybrid_propagates():
    rt = hydrogen("pbe0").calc.get_real_time(duration=0.4, time_step=0.02, direction="z",
                                             strength=0.02)
    assert rt.worst_norm_error < 1e-10 and np.isfinite(rt.dipole).all()


def test_float32_runs_with_the_default_kick():
    """The default kick (0.002) is smaller than the float32 rounding of the atomic-grid energy sum:
    the run completes and reports the drift beyond that rounding instead of aborting."""
    rt = hydrogen(precision="float32").calc.get_real_time(duration=0.6, time_step=0.02,
                                                          direction="z")
    assert np.isfinite(rt.dipole).all() and rt.worst_norm_error < 1e-4


def test_a_meta_gga_propagates_with_the_current_and_keeps_its_energy():
    """r2SCAN sees the gauge-invariant kinetic density of the complex orbitals: the norm is kept
    and the energy drift stays within the propagation's allowance."""
    rt = hydrogen("r2scan").calc.get_real_time(duration=0.4, time_step=0.02, direction="z",
                                               strength=0.02)
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.abs(rt.dipole[:, 2]).max() > 1e-4


def test_the_hartree_kernel_propagates_with_the_frozen_exchange_correlation():
    rt = hydrogen().calc.get_real_time(duration=0.4, time_step=0.02, direction="z",
                                       strength=0.02, kernel="hartree")
    assert rt.worst_norm_error < 1e-10 and np.isfinite(rt.dipole).all()
    assert np.abs(rt.dipole[:, 2]).max() > 1e-4


def cation(moments, xc="lda", precision="float64"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[6, 6, 6])
    atoms.center()
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(method="dft", xc=xc, precision=precision, grid_spacing=0.4, charge=1,
                           basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600})
    return atoms


def test_a_gradient_functional_propagates_a_cation_at_the_default_step():
    """The empty spin channel of H2+ has levels of 140 Hartree under a gradient functional (its
    potential at zero density); they are never occupied and are not in the width the step is held
    to, so the default step runs."""
    rt = cation([0.5, 0.5], xc="pbe0").calc.get_real_time(duration=0.05, direction="z",
                                                          strength=0.02)
    assert rt.worst_norm_error < 1e-10 and np.isfinite(rt.dipole).all()
    assert np.abs(rt.dipole[:, 2]).max() > 1e-5


def test_a_spinor_state_propagates_like_the_unrestricted_one_it_rotates_to():
    """A moment turned in space rotates nothing: the noncollinear cation's dipole follows the
    collinear one, and the spinor orbitals stay orthonormal."""
    kwargs = dict(duration=0.3, time_step=0.02, direction="z", strength=0.02)
    collinear = cation([0.5, 0.5]).calc.get_real_time(**kwargs)
    tilted = cation(np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]])).calc.get_real_time(**kwargs)
    assert tilted.worst_norm_error < 1e-10
    scale = np.abs(collinear.dipole).max()
    assert np.abs(tilted.dipole - collinear.dipole).max() < 1e-4 * scale


def test_a_core_level_width_splits_the_requested_step_into_stable_sub_steps():
    """Water's deepest level makes dt W of the default step 4.6, above the ETRS bound: the run is
    propagated in equal sub-steps and still reports the requested sampling, with the norm kept."""
    atoms = Atoms("OH2", positions=[[0, 0, 0.12], [0, 0.76, -0.47], [0, -0.76, -0.47]],
                  cell=[6.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4,
                           basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0})
    rt = atoms.calc.get_real_time(duration=0.03, time_step=0.005, direction="z", strength=0.01)
    assert len(rt.times) == 7
    assert rt.step_width < 4 and rt.worst_norm_error < 1e-10 and np.isfinite(rt.dipole).all()


@pytest.mark.parametrize("precision, bound", [("float64", 1e-10), ("float32", 1e-4)])
def test_a_kick_that_no_orbital_pair_couples_runs_and_moves_nothing(precision, bound):
    """H2 in the minimal basis holds only s functions: the default kick, across the bond, has a
    generator of rounding noise alone."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.75]])
    atoms.calc = Mandacaru(method="dft", xc="pbe", precision=precision,
                           basis={"name": "NAO-AE", "size": "SZ"})
    rt = atoms.calc.get_real_time(duration=0.1, time_step=0.02, strength=0.02)
    assert rt.worst_norm_error < bound
    # No response across the bond; along it only the propagation's drift from the reference
    # (1.7e-6 at float64), against 1e-2 for a kick that couples.
    assert np.abs(rt.dipole).max() < 1e-4
