# -*- coding: utf-8 -*-
# file: test/algorithms/test_spinor_dft.py

# This code is part of Mandacaru.
# MIT License

"""Two-component (spinor) Kohn-Sham behind ``Mandacaru(method="dft")`` with a
spin-orbit dataset (``paw_dataset="lda-fr"`` / ``"pbe-fr"``), for crystals.

Noncollinear moment vectors start a molecule's spinor Kohn-Sham
(``TestMomentVectors``)."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV

SZ = {"name": "PAW-LCAO", "size": "SZ"}
#: The 0.1 eV confinement with one semicore zeta: a small basis for a test of the response, not of the default basis.
SZ_COMPACT = {**SZ, "energy_shift": 0.1, "semicore_zetas": 1}


def _oh():
    atoms = Atoms("OH", positions=[[0, 0, 0], [0.08, 0, 1.02]],
                  cell=[6, 6, 7])
    atoms.center()
    return atoms


def _spin_moment(calc):
    """``(M_x, M_y, M_z)`` of the converged spinor density (orthonormal basis)."""
    d = np.asarray(calc.native_reference.snapshot()["densities"][0])
    m = d.shape[0] // 2
    up_down = np.trace(d[:m, m:])
    return np.array([2 * up_down.real, -2 * up_down.imag,
                     np.trace(d[:m, :m]).real - np.trace(d[m:, m:]).real])


def _h2_cation(moments):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.06]], cell=[6, 6, 7])
    atoms.center()
    atoms.set_initial_magnetic_moments(moments)
    return atoms


class TestMomentVectors:
    """One moment vector per atom starts spinor Kohn-Sham from the collinear state
    with the moments' lengths, turned per atom. Without a spin-orbit term the
    energy is that of the collinear state whatever the common direction, and the
    spin moment follows it (``crates/mandacaru-core/tests/molecular_spinor_dft.rs``
    pins the same limits). H2+ has a gapped frontier: spinor Kohn-Sham fills
    integer occupations, so a nearly degenerate shell (OH off its axis), which
    collinear Kohn-Sham shares fractionally, is not the same state."""

    @pytest.fixture(scope="class")
    def collinear(self):
        atoms = _h2_cation([0.5, 0.5])
        atoms.calc = Mandacaru(method="dft", grid_spacing=0.4, basis=SZ, charge=1, trace=False)
        return atoms.get_potential_energy()

    @pytest.mark.parametrize("direction", [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    def test_a_common_direction_keeps_the_collinear_energy(self, collinear, direction):
        half = [0.5 * x for x in direction]
        atoms = _h2_cation([half, half])
        atoms.calc = Mandacaru(method="dft", grid_spacing=0.4, basis=SZ, charge=1, trace=False)
        assert atoms.get_potential_energy() == pytest.approx(collinear, abs=1e-6)
        assert atoms.calc.native_reference.snapshot()["method"] == "ghf"
        assert np.allclose(_spin_moment(atoms.calc), direction, atol=1e-6)

    def test_other_methods_and_crystals_refuse_moment_vectors(self):
        atoms = _oh()
        atoms.set_initial_magnetic_moments([[1.0, 0.0, 0.0], [0.0] * 3])
        atoms.calc = Mandacaru(method="uhf", grid_spacing=0.4, basis=SZ, trace=False)
        with pytest.raises(ValueError, match="spinor method"):
            atoms.get_potential_energy()
        crystal = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[4, 4, 4], pbc=True)
        crystal.set_initial_magnetic_moments([[0.0, 0.0, 1.0], [0.0] * 3])
        crystal.calc = Mandacaru(method="dft", basis=SZ, grid_spacing=0.4, trace=False)
        with pytest.raises(NotImplementedError, match="spin-orbit dataset"):
            crystal.get_potential_energy()

    def test_the_spinor_force_is_the_derivative_of_its_energy(self):
        moments = [[0.0, 0.5, 0.0], [0.0, 0.5, 0.0]]
        atoms = _h2_cation(moments)
        atoms.calc = Mandacaru(method="dft", grid_spacing=0.4, basis=SZ, charge=1, trace=False,
                               project_translation=False)
        force = atoms.get_forces()[1, 2]

        def energy(step):
            moved = atoms.copy()
            moved.positions[1, 2] += step
            moved.set_initial_magnetic_moments(moments)
            moved.calc = atoms.calc
            return moved.get_potential_energy()

        coarse, fine = (-(energy(h) - energy(-h)) / (2 * h) for h in (0.004, 0.002))
        assert force == pytest.approx(fine + (fine - coarse) / 3.0, abs=1e-4)


# --------------------------------------------------------------------------- #
# Crystals: two-component Bloch states.
# --------------------------------------------------------------------------- #

#: Diamond Si's basis for the crystal tests: SZ, filtered at 200 eV for the
#: coarse grid (h = 0.34 Angstrom), as test_periodic_dft.py's silicon.
SILICON_BASIS = {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200}


def _silicon(xc="lda", kpts=(2, 2, 2), **options):
    """Diamond Si on the spin-orbit set of ``xc`` (by default), 2x2x2."""
    from ase.build import bulk

    atoms = bulk("Si", "diamond", a=5.43)
    options.setdefault("paw_dataset", "lda-fr" if xc == "lda" else "pbe-fr")
    atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=0.5,
                           kpts={"size": kpts, "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 0.01},
                           basis=SILICON_BASIS, trace=False, **options)
    atoms.get_potential_energy()
    return atoms


def _oxygen_box(moments, xc="lda", **options):
    """O2 in a periodic box at Gamma (a spin crystal), on the scalar set of
    ``xc`` unless ``options`` name another."""
    from ase.build import molecule

    atoms = molecule("O2")
    atoms.set_cell([7.0, 7.0, 7.5])
    atoms.center()
    atoms.pbc = True
    atoms.set_initial_magnetic_moments(None)
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=0.34,
                           smearing={"method": "fermi-dirac", "width": 0.01},
                           basis=SILICON_BASIS, trace=False, **options)
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def spinor_silicon():
    """Diamond Si on ``lda-fr``."""
    return _silicon()


class TestASpinOrbitCrystal:
    """Diamond Si on the LDA spin-orbit set: a non-magnetic insulator in
    Bloch spinors, time reversal imposed."""

    def test_it_is_solved_in_spinors(self, spinor_silicon):
        calc = spinor_silicon.calc
        snapshot = calc.result.snapshot()
        scf = calc.result.scf
        assert scf.converged and snapshot["spinor"]
        assert snapshot["time_reversal"]
        assert calc.get_number_of_spins() == 1
        # 8 spatial functions: 16 spinor bands of one electron each.
        assert calc.get_eigenvalues(kpt=0).shape == (16,)
        # A nonmagnetic spinor crystal keeps its whole space group (the charge carries no spin
        # rotation) and time reversal, so the eight points of the 2x2x2 Gamma mesh (all of them
        # time-reversal invariant) fall into the stars of Gamma (1), L (4) and X (3) of the fcc
        # zone. The energy on the whole mesh (``symmetry=False``, eight points) is the same to
        # 3e-14 Ha (measured on this cell, LDA, tolerance 1e-10).
        assert len(calc.get_ibz_k_points()) == 3
        assert calc.get_k_point_weights() == pytest.approx([0.125, 0.5, 0.375])
        for f in snapshot["occupations"][0]:
            assert np.max(f) <= 1.0 + 1e-12
            assert np.sum(f) == pytest.approx(8.0, abs=1e-8)
        assert calc.get_magnetic_moment() == 0.0
        # Second order for a closed shell: a fraction of a meV for Si.
        assert -1e-3 < scf.spin_orbit_energy * HARTREE_TO_EV < 0.0

    def test_bands_at_a_time_reversal_point_are_kramers_pairs(
            self, spinor_silicon):
        gamma = spinor_silicon.calc.get_eigenvalues(kpt=0)
        assert np.allclose(gamma[0::2], gamma[1::2], atol=1e-10)

    def test_bands_are_even_in_k(self, spinor_silicon):
        k = np.array([[0.13, 0.27, -0.31]])
        plus = spinor_silicon.calc._bands_at(k)
        minus = spinor_silicon.calc._bands_at(-k)
        assert np.allclose(plus, minus, atol=1e-12)

    def test_the_valence_top_splits_off_a_kramers_pair(self, spinor_silicon):
        """At Gamma the p-like valence top (the scalar triplet) is the
        quartet Gamma8 above the pair Gamma7: 58 meV for this coarse SZ
        silicon (DZP h 0.15 A: HISTORY "Phase P step 2").

        The pair is degenerate to rounding (1e-10). The quartet is not exact:
        the basis leaves a splitting of 1.02e-5 eV, a deterministic property
        of this SZ basis (it does not move with the SCF tolerances or with the
        grid spacing, and it ranges from 4.4e-6 to 1.6e-5 eV as the filter
        cutoff goes from 120 to 400 eV), 0.02 % of the 58 meV gap. 2e-5 is
        twice the measured value."""
        top = np.sort(spinor_silicon.calc.get_eigenvalues(kpt=0))[2:8]
        assert np.ptp(top[2:]) < 2e-5 and np.ptp(top[:2]) < 1e-10
        assert 0.04 < top[2] - top[1] < 0.08

    def test_the_spectra_count_one_electron_per_band(self, spinor_silicon):
        calc = spinor_silicon.calc
        energies, dos = calc.dos(width=0.05)
        assert np.trapezoid(dos, energies) == pytest.approx(16.0, abs=1e-6)
        _e, pdos = calc.pdos(width=0.05, energies=energies)
        assert np.allclose(sum(pdos.values()), dos, atol=1e-10)

    def test_spinor_hse06_converges_with_kramers_pairs(self):
        """Diamond Si with HSE06 and spin-orbit coupling (pbe-fr)."""
        atoms = _silicon(xc="hse06", paw_dataset="pbe-fr")
        calc = atoms.calc
        assert calc.result.success
        gamma = calc.get_eigenvalues(kpt=0)
        assert np.allclose(gamma[0::2], gamma[1::2], atol=1e-8)



    def test_spinor_crystal_stress(self):
        """The analytic spinor stress (Rust) of a cubic crystal on its own Gamma-only cell
        (body-centred helium on ``pbe-fr``: two atoms in the cubic cell, the spinor route and
        its forces and stress at 4 spinor levels, where diamond silicon took 7 s until
        2026-12-09); its stress against the reconverged finite difference is gated in the Rust
        tests of the periodic engines (``crates/mandacaru-core/tests/``).

        The whole-mesh model is cubic to the quadrature error of its sphere rules, which keep
        the lab z axis: the shears vanish and the diagonal agrees to 1e-4 eV/A^3."""
        atoms = Atoms("He2", cell=[2.8] * 3, pbc=True,
                      scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]])
        atoms.calc = Mandacaru(method="dft", xc="pbe", paw_dataset="pbe-fr", grid_spacing=0.34,
                               kpts={"size": (1, 1, 1), "gamma": True},
                               smearing={"method": "fermi-dirac", "width": 0.01},
                               basis={**SZ, "filter_cutoff": 200}, symmetry=False, trace=False)
        stress = atoms.get_stress()
        assert stress.shape == (6,)
        assert np.allclose(stress[3:], 0.0, atol=1e-10)
        assert abs(stress[0] - stress[1]) < 1e-10
        assert abs(stress[2] - stress[0]) < 1e-4
        assert abs(stress[0]) > 1e-3
        # The forces of the spinor crystal are analytic too: zero on the sites of the cubic cell.
        assert np.allclose(atoms.get_forces(), 0.0, atol=1e-5)

    def test_wannier_functions_with_the_term(self, spinor_silicon):
        """The SOC crystal's valence: eight spinor functions whose
        Hamiltonian gives back the spinor bands on the mesh -- the split-off
        pair at Gamma included."""
        calc = spinor_silicon.calc
        result = calc.wannier()
        assert result.n_functions == 8
        for kpt, k in enumerate(calc.get_ibz_k_points()):
            assert np.allclose(result.interpolate([k])[0],
                               calc.get_eigenvalues(kpt=kpt)[:8], atol=1e-8)
        top = result.interpolate([[0.0, 0.0, 0.0]])[0][2:]
        assert top[2] - top[1] == pytest.approx(
            np.sort(calc.get_eigenvalues(kpt=0))[4]
            - np.sort(calc.get_eigenvalues(kpt=0))[3], abs=1e-8)
        assert top[2] - top[1] > 0.04




def test_lead_telluride_spin_orbit_coupling_is_negative_and_kramers_degenerate():
    """Rock-salt PbTe on pbe-fr: strong spin-orbit coupling of Pb (Z=82) and Te (Z=52) yields a
    substantially negative spin-orbit energy and exact Kramers degeneracy at the time-reversal
    invariant Gamma point. (Bi2Te3, five atoms in a 30 A cell, took 5 s until 2026-12-09.)"""
    from ase.build import bulk

    atoms = bulk("PbTe", "rocksalt", a=6.46)
    atoms.calc = Mandacaru(
        method="dft",
        xc="pbe",
        paw_dataset="pbe-fr",
        basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": True},
        kpts={"size": (1, 1, 1), "gamma": True},
        grid_spacing=0.5,
        trace=False,
        periodic_scf_options={"max_iterations": 60},
    )
    atoms.get_potential_energy()
    snapshot = atoms.calc.result.snapshot()
    assert snapshot["converged"] and snapshot["spinor"]
    assert snapshot["time_reversal"]
    # Measured -0.126 eV (Gamma only, SZ, grid 0.5).
    assert atoms.calc.result.scf.spin_orbit_energy * HARTREE_TO_EV < -0.05
    gamma = atoms.calc.get_eigenvalues(kpt=0)
    assert np.allclose(gamma[0::2], gamma[1::2], atol=1e-10)


def _h2_crystal(moments, symmetry, xc="lda", **options):
    """H2 stretched to 2 A along z in a cubic periodic box at Gamma, on the spin-orbit set of
    ``xc`` (two H atoms that do not bind: the triplet stays magnetic). The point group is
    ``D4h``, so the magnetic group of a moment along ``x`` or ``z`` is a proper subgroup of the
    space group."""
    atoms = Atoms("H2", cell=[6.0] * 3, pbc=True, positions=[[3.0, 3.0, 2.0], [3.0, 3.0, 4.0]])
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(
        method="dft", xc=xc, paw_dataset=f"{xc}-fr", grid_spacing=0.45, trace=False,
        basis={**SZ, "filter_cutoff": 200}, kpts={"size": (1, 1, 1), "gamma": True},
        symmetry=symmetry, periodic_scf_options={"max_iterations": 200, "tolerance": 1e-9},
        **options)
    atoms.get_potential_energy()
    return atoms


class TestCrystalMomentVectors:
    """One moment vector per atom starts a crystal on a spin-orbit dataset from a noncollinear
    magnetization. The coupling of hydrogen is tiny, so the energy of the converged state does not
    depend on the direction the start points along, whether the magnetic group is used or not
    (``crates/mandacaru-core/tests/setup_symmetry_magnetic.rs`` counts the group itself)."""

    @pytest.fixture(scope="class")
    def along_z(self):
        return _h2_crystal([1.0, 1.0], symmetry=False).get_potential_energy()

    def test_a_vector_along_z_is_the_scalar_start(self, along_z):
        atoms = _h2_crystal([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], symmetry=False)
        assert atoms.get_potential_energy() == pytest.approx(along_z, abs=1e-9)

    @pytest.mark.parametrize(
        ("direction", "symmetry"),
        [([1.0, 0.0, 0.0], False), ([1.0, 0.0, 0.0], True), ([1.0, 1.0, 0.0], True),
         ([0.3, 0.0, 1.0], True), ([1.0, 2.0, 2.0], False), ([1.0, 2.0, 2.0], True)],
    )
    def test_every_start_direction_reaches_the_same_state(self, along_z, direction, symmetry):
        atoms = _h2_crystal([direction, direction], symmetry=symmetry)
        snapshot = atoms.calc.result.snapshot()
        assert snapshot["converged"] and snapshot["spinor"]
        assert atoms.get_potential_energy() == pytest.approx(along_z, abs=1e-7)
        assert snapshot["magnetic_moment"] == pytest.approx(2.0, abs=0.01)


class TestFloat32SpinorCrystals:
    """Spinor crystals at ``precision="float32"`` run where float64 runs."""

    def test_a_noncollinear_pbe_magnet_converges_at_float32(self):
        """The stretched H2 triplet with its moments along ``x`` on ``pbe-fr``. Its float32 run
        stopped after four SCF iterations with an infinite flux until 2026-12-14: the second
        change of the noncollinear PBE point overflowed in the tail of the density (``n`` near
        1e-8, ``|m| / n`` near 1e-2)."""
        energies = {}
        for precision in ("float64", "float32"):
            atoms = _h2_crystal([[1.0, 0.0, 0.0]] * 2, symmetry=False, xc="pbe",
                                precision=precision)
            snapshot = atoms.calc.result.snapshot()
            assert snapshot["converged"] and snapshot["spinor"]
            assert snapshot["magnetic_moment"] == pytest.approx(2.0, abs=0.01)
            energies[precision] = atoms.get_potential_energy()
        assert energies["float32"] == pytest.approx(energies["float64"], abs=1e-3)

    def test_a_spinor_hse06_crystal_runs_at_float32(self):
        """Diamond Si with HSE06 on ``pbe-fr`` at Gamma, a time-reversal-symmetric crystal. The
        float32 run was refused until 2026-12-14: its spheres' magnetization, the norm of the
        float32 rounding of a zero moment, measured 4.3e-6 of the charge against a limit of 1e-6
        (now 512 roundings at float32)."""
        calc = _silicon(xc="hse06", kpts=(1, 1, 1), precision="float32").calc
        assert calc.result.success
        gamma = calc.get_eigenvalues(kpt=0)
        assert np.allclose(gamma[0::2], gamma[1::2], atol=1e-4)


def _cuh(charge=0, moments=None, basis=SZ, grid_spacing=0.35, **options):
    """CuH on ``lda-fr`` with a Cu 3d Hubbard shell at ``U = 0`` (the reference of the response)."""
    atoms = Atoms("CuH", positions=[[4.0, 4.0, 3.25], [4.0, 4.0, 4.75]], cell=[8.0] * 3, pbc=False)
    if moments is not None:
        atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(
        method="dft", xc="lda", paw_dataset="lda-fr", basis=basis, grid_spacing=grid_spacing,
        hubbard_u={"Cu": {"l": "d", "U": 0.0}}, charge=charge, trace=False, **options)
    atoms.get_potential_energy()
    return atoms


class TestSpinorMoleculeLinearResponse:
    """A molecule on a spin-orbit dataset takes ``smearing=`` (Fermi-Dirac) and its
    ``hubbard_response`` runs on the smeared spinor reference (the sum over states and the
    magnetic case are gated in ``crates/mandacaru-core/tests/molecular_hubbard_response.rs``)."""

    def test_the_response_runs_on_a_smeared_spinor_reference(self):
        atoms = _cuh(smearing={"method": "fermi-dirac", "width": 0.01 * HARTREE_TO_EV})
        snapshot = atoms.calc.native_reference.snapshot()
        assert snapshot["method"] == "ghf" and snapshot["smearing_width"] == pytest.approx(0.01)
        coarse = atoms.calc.hubbard_response(alphas=(0.05,))
        fine = atoms.calc.hubbard_response(alphas=(0.025,))
        assert coarse.channels == 1 and coarse.u_charge[0, 0] > 0.0
        assert np.allclose(coarse.chi0, fine.chi0, rtol=2e-3)

    def test_a_fractional_spinor_state_has_the_forces_of_its_free_energy(self):
        """The force of a Fermi-Dirac spinor state is that of the Mermin free energy at fixed
        occupations (its derivative is gated in ``crates/mandacaru-core/tests/``): on the axis of
        CuH it is along the bond, equal and opposite on the two atoms."""
        atoms = _cuh(smearing={"method": "fermi-dirac", "width": 0.3})
        assert atoms.calc.native_reference.snapshot()["ensemble"]
        forces = atoms.get_forces()
        assert np.isfinite(forces).all() and abs(forces[:, 2]).min() > 0.1
        assert forces.sum(axis=0) == pytest.approx(0.0, abs=1e-6)
        assert forces[:, :2] == pytest.approx(0.0, abs=1e-6)

    def test_a_magnetic_cation_has_two_spin_channels_and_a_j(self):
        # A Fermi-Dirac filling is time-reversal symmetric: the magnetic state is the noncollinear start's.
        atoms = _cuh(charge=1, moments=[[0.36, 0.48, 0.8], [0.0] * 3], basis=SZ_COMPACT, grid_spacing=0.5)
        resp = atoms.calc.hubbard_response(alphas=(0.05,))
        assert resp.channels == 2 and resp.j_response is not None

    def test_other_smearings_and_noncollinear_starts_work_or_refuse(self):
        atoms = Atoms("CuH", positions=[[4.0, 4.0, 3.25], [4.0, 4.0, 4.75]], cell=[8.0] * 3)
        atoms.calc = Mandacaru(method="dft", xc="lda", paw_dataset="lda-fr", basis=SZ, grid_spacing=0.35,
                               smearing={"method": "gaussian", "width": 0.1}, trace=False)
        assert np.isfinite(atoms.get_potential_energy())
        atoms.set_initial_magnetic_moments([[0.0, 0.0, 1.0], [0.0] * 3])
        atoms.calc = Mandacaru(method="dft", xc="lda", basis=SZ, grid_spacing=0.35, charge=1, trace=False,
                               smearing={"method": "fermi-dirac", "width": 0.1})
        assert np.isfinite(atoms.get_potential_energy())
