"""``Mandacaru.get_real_time``: the request reaches the native propagator, the spectrum's
first line sits at the first bright Casida root of ``get_excitations``, a crystal runs in the
velocity gauge with its dielectric function, the refusals name what is missing, and each call
writes one ``[REAL TIME]`` block. ``Mandacaru.get_dielectric_function``: the frequency-domain
dielectric function of a crystal, its refusals and its ``[DIELECTRIC FUNCTION]`` block.

H2 on a PAW-LCAO DZP basis, and an H2 chain (SZ, Gamma). Needs ``MANDACARU_PAW_PATH``."""

import re

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.utils import parse_output


def hydrogen(tmp_path=None, **options):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
    atoms.center()
    settings = dict(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                    grid_spacing=0.3)
    settings.update(options)
    if tmp_path is not None:
        settings["txt"] = str(tmp_path / "run.log")
    atoms.calc = Mandacaru(**settings)
    return atoms


def test_the_spectrum_peaks_at_the_bright_casida_root(tmp_path):
    atoms = hydrogen(tmp_path, grid_spacing=0.4)
    rt = atoms.calc.get_real_time(duration=6.0, time_step=0.02, direction="z")
    assert rt.times.shape == (rt.steps + 1,) and rt.dipole.shape == (rt.steps + 1, 3)
    assert rt.propagator == "etrs" and rt.kick == "density" and rt.gauge == "length"
    assert rt.step_width <= rt.step_width_bound
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    # The kick along the bond excites the sigma_u roots only; the tallest line has the largest
    # f_z = 2 omega mu_z^2.
    casida = atoms.calc.get_excitations(9, approximation="casida")
    bright = int(np.argmax(casida.energies * casida.transition_dipoles[:, 2] ** 2))
    energies = np.linspace(5.0, 40.0, 3501)
    spectrum = rt.strength_function(energies, damping=0.5)
    assert np.all(np.isfinite(spectrum))
    peak = energies[int(np.argmax(spectrum))]
    assert abs(peak - casida.energies[bright]) < 0.15
    alpha = rt.polarizability(energies[:5], damping=0.5)
    assert alpha.dtype == np.complex128
    block = parse_output(str(tmp_path / "run.log"))["steps"][-1]["real_time"]
    assert block["propagator"] == "etrs" and block["kick"] == "density"
    assert int(block["steps"]) == rt.steps
    assert "fock_builds" in block and "step_width_bound" in block


def test_float32_real_time_propagates_and_its_difference_from_float64_is_reported():
    """At float32 the propagation runs in float32: the dipole is finite, the orbitals stay
    orthonormal to float32 rounding (1e-4 after the 50 steps; 1e-8 at float64), and the
    difference from float64 is printed; the energy drift below the float32 resolution of the total
    energy is not counted."""
    runs = {}
    for precision in ("float64", "float32"):
        rt = hydrogen(precision=precision).calc.get_real_time(duration=1.0, time_step=0.02,
                                                              direction="z")
        runs[precision] = rt
        norm = 1e-8 if precision == "float64" else 1e-4
        assert np.isfinite(rt.dipole).all() and rt.worst_norm_error < norm
    difference = np.abs(runs["float32"].dipole - runs["float64"].dipole).max()
    print(f"float32 real-time dipole differs from float64 by {difference:.3e} "
          f"(scale {np.abs(runs['float64'].dipole).max():.3e})")
    assert np.isfinite(difference)


@pytest.mark.parametrize("xc", ["pbe", "b3lyp"])
def test_a_float32_water_propagates_from_its_own_float32_state(xc):
    """A float32 water propagates in float32 from its float32 SCF state (it once refused as "not
    stationary", its float32 density checked against a float64 Fock matrix): the dipole is
    finite and the orbitals stay orthonormal to float32 rounding."""
    atoms = Atoms("OH2", positions=[[0, 0, 0.119262], [0, 0.763239, -0.477047],
                                    [0, -0.763239, -0.477047]])
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="dft", xc=xc, basis={"name": "NAO-AE", "size": "SZ"},
                           precision="float32")
    rt = atoms.calc.get_real_time(duration=0.1, time_step=0.002, direction="z")
    assert np.isfinite(rt.dipole).all() and rt.worst_norm_error < 1e-4


def test_a_float32_spin_orbit_molecule_propagates_in_float32():
    """A float32 spin-orbit H2 propagates its spinors in float32 from its float32 spinor state (it
    once propagated the state widened to float64): the dipole is finite and the spinors stay
    orthonormal to float32 rounding."""
    rt = hydrogen(paw_dataset="lda-fr", precision="float32",
                  basis={"name": "PAW-LCAO", "size": "SZ"}).calc.get_real_time(
        duration=0.2, time_step=0.01, direction="z")
    assert np.isfinite(rt.dipole).all() and rt.worst_norm_error < 1e-4


def test_the_atomic_units_view_and_the_spin_kick():
    atoms = hydrogen(atomic_units=True)
    rt = atoms.calc.get_real_time(duration=2.0, time_step=0.2, direction="z", strength=1e-3,
                                  kick="spin")
    assert rt.time_unit == "au" and abs(rt.times[1] - 0.2) < 1e-12
    assert abs(rt.strength - 1e-3) < 1e-15 and rt.kick == "spin"


def test_refusals_name_what_is_missing():
    atoms = hydrogen()
    with pytest.raises(ValueError, match="etrs"):
        atoms.calc.get_real_time(duration=0.1, propagator="crank-nicolson")
    with pytest.raises(ValueError, match="time_step"):
        atoms.calc.get_real_time(duration=1.0, time_step=0.5, propagator="aetrs")
    with pytest.raises(ValueError, match="direction"):
        atoms.calc.get_real_time(duration=0.1, direction="w")
    with pytest.raises(ValueError, match="kpts"):
        atoms.calc.get_real_time(duration=0.1, kpts=(2, 2, 2))
    with pytest.raises(ValueError, match="kernel"):
        atoms.calc.get_real_time(duration=0.1, kernel="bse")


@pytest.mark.parametrize("kernel", ["independent", "hartree"])
def test_a_masked_kernel_peaks_at_its_own_linear_response_root(kernel):
    """``kernel`` masks the Fock builder's terms as for a crystal: ``"independent"`` freezes the
    whole Fock matrix, ``"hartree"`` the exchange-correlation term. Each spectrum's tallest line
    sits at the bright Casida root of the same kernel, and the frozen run keeps its energy."""
    atoms = hydrogen()
    rt = atoms.calc.get_real_time(duration=6.0, time_step=0.01, direction="z", kernel=kernel)
    assert rt.kernel == kernel and rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    casida = atoms.calc.get_excitations(9, approximation="casida", kernel=kernel)
    bright = int(np.argmax(casida.energies * casida.transition_dipoles[:, 2] ** 2))
    energies = np.linspace(5.0, 40.0, 3501)
    peak = energies[int(np.argmax(rt.strength_function(energies, damping=0.5)))]
    assert abs(peak - casida.energies[bright]) < 0.15


def test_rvv10_propagates_with_the_ground_states_fock_builder():
    """``pbe+rvv10`` propagates on the ground state's Fock builder, which carries the nonlocal
    correlation: the run keeps its norm and its energy. (Its linear-response kernel is gated by
    exact identities in Rust; the rVV10 kernel moves H2's bright root by 6e-3 eV, which a spectrum
    does not resolve.)"""
    rt = hydrogen(xc="pbe+rvv10").calc.get_real_time(duration=0.3, time_step=0.01, direction="z")
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.all(np.isfinite(rt.dipole))


def test_spinor_rvv10_propagates_with_norm_and_energy():
    """A spinor ``pbe+rvv10`` molecule propagates on the spinor Fock builder (which carries
    the nonlocal rVV10 correlation) and conserves norm and energy."""
    rt = hydrogen(
        xc="pbe+rvv10",
        paw_dataset="pbe-fr",
        basis={"name": "PAW-LCAO", "size": "SZ"},
    ).calc.get_real_time(duration=0.2, time_step=0.01, direction="z")
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.all(np.isfinite(rt.dipole))


def test_spinor_r2scan_propagates_with_norm_and_energy():
    """A spinor ``r2scan`` molecule propagates with the noncollinear gauge-invariant kinetic
    density and current Fock operator, conserving norm and energy."""
    rt = hydrogen(
        xc="r2scan",
        paw_dataset="pbe-fr",
        basis={"name": "PAW-LCAO", "size": "SZ"},
    ).calc.get_real_time(duration=0.2, time_step=0.01, direction="z")
    assert rt.functional == "r2scan"
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.all(np.isfinite(rt.dipole))


def test_the_hartree_kernel_runs_meta_gga_and_refuses_what_it_cannot_freeze():
    rt = hydrogen(xc="r2scan").calc.get_real_time(duration=0.1, kernel="hartree")
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    with pytest.raises(NotImplementedError, match="Hartree-Fock"):
        hydrogen(method="rhf", xc=None).calc.get_real_time(duration=0.1, kernel="hartree")
    with pytest.raises(NotImplementedError, match="hybrid"):
        hydrogen(xc="hse06").calc.get_real_time(duration=0.1, kernel="hartree")


BOHR = 0.529177210903


def chain(tmp_path=None, **options):
    """H2 (1.4 Bohr bond) along x in a 6 x 8 x 8 Bohr cell: a centrosymmetric insulator."""
    atoms = Atoms("H2", positions=[[2.3 * BOHR, 4.0 * BOHR, 4.0 * BOHR],
                                   [3.7 * BOHR, 4.0 * BOHR, 4.0 * BOHR]],
                  cell=[6.0 * BOHR, 8.0 * BOHR, 8.0 * BOHR], pbc=True)
    settings = dict(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                    grid_spacing=0.6 * BOHR, kpts={"size": (1, 1, 1), "gamma": True},
                    smearing={"method": "fermi-dirac", "width": 0.01}, trace=False)
    settings.update(options)
    if tmp_path is not None:
        settings["txt"] = str(tmp_path / "run.log")
    atoms.calc = Mandacaru(**settings)
    return atoms


def test_a_crystal_propagates_in_the_velocity_gauge(tmp_path):
    atoms = chain(tmp_path)
    rt = atoms.calc.get_real_time(duration=1.0, time_step=0.01, direction="x")
    assert rt.periodic and rt.dipole is None and rt.current.shape == (rt.steps + 1, 3)
    assert rt.gauge == "velocity" and rt.kernel == "adiabatic" and rt.mesh == (1, 1, 1)
    assert rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert rt.electrons == 2 and len(rt.diamagnetic) == 1 and rt.diamagnetic[0] > 0
    # A PAW crystal carries the exact one-center Hartree (v26.12.11): its projected matrices are an
    # Im D channel the band sum misses, so the adiabatic run measures the static response by
    # self-consistency at a fixed field, as DFT+U and a meta-GGA do.
    assert rt.diamagnetic_source == "static field"
    epsilon = rt.dielectric_function(np.linspace(2.0, 30.0, 8), damping=1.0)
    assert epsilon.dtype == np.complex128 and np.all(np.isfinite(epsilon))
    block = parse_output(str(tmp_path / "run.log"))["steps"][-1]["real_time"]
    assert block["kernel"] == "adiabatic" and block["gauge"] == "velocity"
    assert "diamagnetic_sum" in block and "mesh" in block
    # the run log says what the run used of the symmetry: the view's own text, one owner
    assert block["symmetry"] == rt.symmetry
    assert re.fullmatch(r"operations: \d+, k-points propagated: 1 of 1|whole mesh \(.+\)", rt.symmetry)
    with pytest.raises(ValueError, match="dielectric_function"):
        rt.strength_function(np.linspace(2.0, 30.0, 8))
    with pytest.raises(ValueError, match="dielectric_function"):
        hydrogen().calc.get_real_time(duration=0.2, time_step=0.01).dielectric_function([5.0])
    with pytest.raises(ValueError, match="exponential"):
        rt.dielectric_function(np.linspace(2.0, 30.0, 8), window="gaussian")


def test_direction_all_gives_the_tensor_of_three_runs(tmp_path):
    atoms = chain(tmp_path)
    rt = atoms.calc.get_real_time(duration=0.5, time_step=0.01, direction="all",
                                  kernel="independent")
    nt = rt.steps + 1
    assert rt.current.shape == (nt, 3, 3) and rt.corrected.shape == (nt, 3, 3)
    assert rt.along.shape == (nt, 3) and rt.energy.shape == (nt, 3)
    assert len(rt.diamagnetic) == 3 and len(rt.direction) == 9
    epsilon = rt.dielectric_function(np.linspace(2.0, 30.0, 8), damping=1.0)
    assert epsilon.shape == (8, 3, 3) and np.all(np.isfinite(epsilon))
    block = parse_output(str(tmp_path / "run.log"))["steps"][-1]["real_time"]
    assert len(str(block["diamagnetic_sum"]).split()) == 3


def test_a_crystal_refuses_the_length_gauge_and_the_spin_kick():
    atoms = chain()
    with pytest.raises(ValueError, match="velocity"):
        atoms.calc.get_real_time(duration=0.1, gauge="length")
    with pytest.raises(ValueError, match="density"):
        atoms.calc.get_real_time(duration=0.1, kick="spin")
    with pytest.raises(ValueError, match="hartree"):
        atoms.calc.get_real_time(duration=0.1, kernel="rpa")


def test_r2scan_propagates_with_the_gauge_invariant_kinetic_density():
    rt = hydrogen(xc="r2scan").calc.get_real_time(duration=0.5, time_step=0.01, direction="z")
    assert rt.functional == "r2scan" and rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.all(np.isfinite(rt.dipole))


def test_a_spin_orbit_crystal_has_its_dielectric_function_and_excitons():
    """The H2 chain on a spin-orbit dataset (a spinor crystal) has a dielectric function, its
    momentum matrix carrying the spin-orbit velocity (gated in Rust on solid xenon): hydrogen's
    coupling is negligible, so its tensor is the collinear chain's; its excitons are spinor
    pairs, ``spin="singlet"`` only."""
    energies = [0.0, 10.0, 20.0]
    scalar = chain(grid_spacing=0.8 * BOHR)
    collinear = scalar.calc.get_dielectric_function(energies, damping=1.0)
    spinor = chain(paw_dataset="lda-fr", grid_spacing=0.8 * BOHR)
    view = spinor.calc.get_dielectric_function(energies, damping=1.0)
    assert np.allclose(view.tensor, collinear.tensor, rtol=1e-6, atol=1e-8)
    excitons = spinor.calc.get_excitations(1)
    assert excitons.transitions == 4 * scalar.calc.get_excitations(1).transitions
    with pytest.raises(ValueError, match="singlet"):
        spinor.calc.get_excitations(1, spin="triplet")


def test_a_band_window_that_cuts_a_multiplet_is_refused_by_name():
    """The spinor H2 chain's four bands are two Kramers pairs, so ``bands=(1, 1)`` keeps one band
    of each: the dielectric function (independent particles and the Bethe-Salpeter kernel) and
    the excitons refuse it, naming both edge bands, the k-point, the splitting and the window
    that keeps whole pairs, and that window runs."""
    atoms = chain(paw_dataset="lda-fr")
    for kernel in ("independent", "bse"):
        with pytest.raises(ValueError, match=r"bands=\(1, 1\) cuts a degenerate multiplet") as refused:
            atoms.calc.get_dielectric_function([5.0], kernel=kernel, bands=(1, 1))
        message = str(refused.value)
        assert "the valence edge, band 1, is" in message and "from band 0" in message
        assert "the conduction edge, band 2, is" in message and "from band 3" in message
        assert re.search(r"eV from band 0, which the window leaves out, at k = \[0\.0000, 0\.0000, 0\.0000\]",
                         message)
        assert message.endswith("at every k-point of the run: bands=(2, 2)")
    with pytest.raises(ValueError, match="cuts a degenerate multiplet"):
        atoms.calc.get_excitations(1, bands=(1, 1))
    whole = atoms.calc.get_dielectric_function([5.0], kernel="independent", bands=(2, 2))
    assert whole.static_tensor[0, 0] > 1


def test_a_crystal_has_a_frequency_domain_dielectric_function(tmp_path):
    atoms = chain(tmp_path)
    view = atoms.calc.get_dielectric_function(np.linspace(0.0, 30.0, 7), damping=1.0)
    assert view.kernel == "hartree" and view.mesh == (1, 1, 1) and view.energy_unit == "eV"
    assert view.tensor.shape == (7, 3, 3) and view.epsilon.shape == (7,)
    assert view.loss.shape == view.absorption.shape == (7,) and view.static_tensor.shape == (3, 3)
    assert view.static_tensor[0, 0] > 1 and view.sum_rule[0, 0] > 0 and view.vectors > 0
    along = atoms.calc.get_dielectric_function([5.0], kernel="independent", direction="x")
    assert along.cutoff is None and along.vectors == 0 and along.direction == [1.0, 0.0, 0.0]
    assert np.isclose(along.epsilon[0], along.tensor[0, 0, 0])
    block = parse_output(str(tmp_path / "run.log"))["steps"][-1]["dielectric_function"]
    assert block["kernel"] == "independent" and "static_dielectric_diagonal" in block
    assert view.kpoints_diagonalized == 1
    # The projected matrices of the sphere Hartree are not rotated, so a PAW crystal keeps the whole
    # mesh (here one point) and says why.
    assert block["symmetry"] == "whole mesh (the projected matrices of the sphere Hartree are not rotated)"
    bse = atoms.calc.get_dielectric_function([5.0], kernel="bse", damping=1.0)
    assert bse.kpoints_diagonalized == bse.kpoints
    assert parse_output(str(tmp_path / "run.log"))["steps"][-1]["dielectric_function"][
        "symmetry"
    ].startswith("whole mesh (the Bethe-Salpeter")
    model = atoms.calc.get_dielectric_function([5.0], kernel="long-range", damping=1.0)
    assert model.kernel == "long-range" and model.alpha > 0 and view.alpha is None
    adiabatic = atoms.calc.get_dielectric_function([5.0], kernel="adiabatic", damping=1.0)
    assert adiabatic.kernel == "adiabatic" and adiabatic.static_tensor[0, 0] > 1.0
    assert not np.isclose(adiabatic.static_tensor[0, 0], view.static_tensor[0, 0])
    with pytest.raises(ValueError, match="long-range"):
        atoms.calc.get_dielectric_function([5.0], alpha=0.2)
    with pytest.raises(ValueError, match="hartree"):
        atoms.calc.get_dielectric_function([5.0], kernel="rpa")
    with pytest.raises(ValueError, match="tensor"):
        atoms.calc.get_dielectric_function([5.0], direction="all")
    with pytest.raises(ValueError, match="crystal"):
        hydrogen().calc.get_dielectric_function([5.0])


def test_a_crystal_rvv10_propagates():
    """W2.1-A: crystal ``pbe+rvv10`` propagates in real time with norm and energy conservation."""
    rvv = chain(xc="pbe+rvv10", paw_dataset="pbe-sr", grid_spacing=0.8 * BOHR)
    rt = rvv.calc.get_real_time(duration=0.3, time_step=0.01, direction="x")
    assert rt.periodic and rt.worst_norm_error < 1e-10 and rt.energy_drift < 0.05
    assert np.all(np.isfinite(rt.current))


def test_a_crystal_r2scan_has_dielectric_and_bse():
    """W2.1-A: crystal ``r2scan`` computes dielectric functions (independent, hartree,
    long-range, bse) and BSE excitons carrying the exact ``v_tau`` velocity commutator."""
    meta = chain(xc="r2scan", grid_spacing=0.8 * BOHR)
    for kernel in ("independent", "hartree", "long-range", "bse"):
        view = meta.calc.get_dielectric_function([5.0, 10.0], damping=1.0, kernel=kernel)
        assert view.kernel == kernel
        assert np.all(np.isfinite(view.tensor)) and view.static_tensor[0, 0] > 1.0
    excitons = meta.calc.get_excitations(1)
    assert len(excitons.energies) == 1 and np.all(np.isfinite(excitons.energies))


def test_molecular_real_time_direction_all_matches_single_axis_runs():
    mol = hydrogen()
    rt_all = mol.calc.get_real_time(duration=0.3, time_step=0.01, direction="all")
    assert not rt_all.periodic
    assert rt_all.dipole.ndim == 3 and rt_all.dipole.shape[1:] == (3, 3)
    assert rt_all.momentum.shape == rt_all.dipole.shape
    assert rt_all.along.shape == (len(rt_all.times), 3)
    assert rt_all.energy.shape == (len(rt_all.times), 3)
    assert rt_all.norm_error.shape == (len(rt_all.times), 3)
    energies = np.array([5.0, 10.0])
    alpha_all = rt_all.polarizability(energies, damping=0.5)
    assert alpha_all.shape == (2, 3, 3)
    for col, axis in enumerate(("x", "y", "z")):
        single = mol.calc.get_real_time(duration=0.3, time_step=0.01, direction=axis)
        assert np.allclose(rt_all.dipole[:, :, col], single.dipole, atol=1e-12, rtol=0)
        assert np.allclose(rt_all.along[:, col], single.along, atol=1e-12, rtol=0)
        assert np.allclose(rt_all.energy[:, col], single.energy, atol=1e-12, rtol=0)
        assert np.allclose(alpha_all[:, col, col], single.polarizability(energies, damping=0.5), atol=1e-12, rtol=0)


def test_save_crystal_load_crystal_runs_real_time(tmp_path):
    snap = tmp_path / "chain.json"
    atoms = chain(tmp_path, save_crystal=str(snap))
    in_mem = atoms.calc.get_real_time(duration=0.3, time_step=0.01, direction="x")

    reloaded = chain(tmp_path / "reload", load_crystal=str(snap))
    from_snap = reloaded.calc.get_real_time(duration=0.3, time_step=0.01, direction="x")
    assert np.allclose(in_mem.current, from_snap.current, atol=1e-10, rtol=1e-10)
    assert np.allclose(in_mem.along, from_snap.along, atol=1e-10, rtol=1e-10)
