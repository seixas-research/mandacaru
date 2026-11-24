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
        with pytest.raises(NotImplementedError, match="need method='dft'"):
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
    atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=0.34,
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

    @pytest.mark.slow
    def test_spinor_hse06_halves_a_mesh_with_non_trim_points_by_time_reversal(self):
        """HSE06 with spin-orbit coupling on 3x1x1 (k = 0, +-1/3): time reversal merges the +-1/3
        points, and the exact exchange builds the states at -1/3 as the Kramers partners of those
        at 1/3 (Q11/SH-5); the force of the displaced cell is the analytic one (Rust), equal to
        the whole mesh's (gated in ``periodic_hybrid_halved_mesh.rs``). Measured 65 s on the
        whole mesh."""
        from ase.build import bulk

        atoms = bulk("Si", "diamond", a=5.43)
        atoms.positions[1] += [0.05, -0.03, 0.02]
        atoms.calc = Mandacaru(method="dft", xc="hse06", paw_dataset="pbe-fr", grid_spacing=0.8,
                               kpts={"size": (3, 1, 1), "gamma": True},
                               smearing={"method": "fermi-dirac", "width": 0.01},
                               basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
                               parallelization={"threads": 1}, trace=False)
        forces = atoms.get_forces()
        weights = atoms.calc.periodic_problem.weights
        assert np.allclose(sorted(weights), [1 / 3, 2 / 3])
        # The displaced atom is pulled back. (The accuracy is gated in Rust; at this coarse grid
        # the egg-box term leaves a net force of 0.1-0.2 eV/A, as it does for PBE.)
        assert np.all(np.isfinite(forces))
        assert np.all(np.sign(forces[1]) == -np.sign([0.05, -0.03, 0.02]))

    @pytest.mark.slow
    def test_spinor_crystal_forces(self, spinor_silicon):
        """The analytic spinor force (Rust); the ideal crystal's vanish by symmetry. Measured 48 s
        (the SCF of the shared fixture is charged to the first test that uses it)."""
        forces = spinor_silicon.calc.get_forces(spinor_silicon)
        assert forces.shape == (2, 3)
        assert np.allclose(forces, 0.0, atol=1e-6)

    def test_spinor_crystal_stress(self):
        """The analytic spinor stress (Rust) of ideal Si on its own Gamma-only crystal. The 2x2x2 mesh took 138 s idle and
        191-211 s under load (over the 180 s budget); its stress against the reconverged finite difference is gated in
        ``test/migration/test_native_periodic_response.py``.

        The whole-mesh model is cubic only to the quadrature error of its sphere rules, which keep the lab z axis (see
        ``dev_plan/PAW_MIGRATION_LOG.md``, P2 / 3c-i): the shears (2e-13 measured) and ``xx - yy`` (0) vanish, ``zz - xx`` is
        3.4e-5 eV/A^3 of a stress of -0.405 (measured at grid 0.34), and the gate on it is 1e-4."""
        atoms = _silicon(kpts=(1, 1, 1))
        stress = atoms.calc.get_stress(atoms)
        assert stress.shape == (6,)
        assert np.allclose(stress[3:], 0.0, atol=1e-10)
        assert abs(stress[0] - stress[1]) < 1e-10
        assert abs(stress[2] - stress[0]) < 1e-4
        assert stress[0] < -0.1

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


@pytest.mark.slow
def test_a_magnetic_crystal_with_spin_orbit_coupling():
    """The O2 triplet in a box on ``lda-fr`` with collinear moments: the
    spin-orbit term lowers the energy, and the crystal is solved on the
    whole mesh."""
    atoms = _oxygen_box([1.0, 1.0], paw_dataset="lda-fr")
    snapshot = atoms.calc.result.snapshot()
    assert snapshot["converged"] and snapshot["spinor"]
    assert not snapshot["time_reversal"]
    assert snapshot["magnetic_moment"] == pytest.approx(2.0, abs=0.01)
    assert atoms.calc.result.scf.spin_orbit_energy < 0.0
    assert atoms.calc.get_magnetic_moment() == pytest.approx(
        snapshot["magnetic_moment"])


def test_bi2te3_spin_orbit_coupling_opens_band_gap():
    """Bulk Bi2Te3 on pbe-fr: strong spin-orbit coupling of Bi (Z=83)
    and Te (Z=52) yields a substantial negative spin-orbit energy and
    exact Kramers degeneracy at time-reversal invariant points."""
    from ase.spacegroup import crystal

    atoms = crystal(
        symbols=["Te", "Bi", "Te"],
        basis=[(0, 0, 0.2117), (0, 0, 0.3990), (0, 0, 0.0)],
        spacegroup=166,
        cellpar=[4.383, 4.383, 30.487, 90, 90, 120],
        primitive_cell=True,
    )
    atoms.calc = Mandacaru(
        method="dft",
        xc="pbe",
        paw_dataset="pbe-fr",
        basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": True},
        kpts={"size": (2, 2, 2), "gamma": True},
        grid_spacing=0.25,
        trace=False,
        periodic_scf_options={"max_iterations": 30},
    )
    atoms.get_potential_energy()
    snapshot = atoms.calc.result.snapshot()
    assert snapshot["converged"] and snapshot["spinor"]
    assert snapshot["time_reversal"]
    assert atoms.calc.result.scf.spin_orbit_energy * HARTREE_TO_EV < -0.5
    gamma = atoms.calc.get_eigenvalues(kpt=0)
    assert np.allclose(gamma[0::2], gamma[1::2], atol=1e-10)


def _h2_crystal(moments, symmetry):
    """H2 stretched to 2 A along z in a cubic periodic box at Gamma, on ``lda-fr`` (two H atoms that
    do not bind: the triplet stays magnetic). The point group is ``D4h``, so the magnetic group of
    a moment along ``x`` or ``z`` is a proper subgroup of the space group."""
    atoms = Atoms("H2", cell=[6.0] * 3, pbc=True, positions=[[3.0, 3.0, 2.0], [3.0, 3.0, 4.0]])
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(
        method="dft", xc="lda", paw_dataset="lda-fr", grid_spacing=0.45, trace=False,
        basis={**SZ, "filter_cutoff": 200}, kpts={"size": (1, 1, 1), "gamma": True},
        symmetry=symmetry, periodic_scf_options={"max_iterations": 200, "tolerance": 1e-9})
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

    def test_all_three_components_with_the_magnetic_group_refuse_by_name(self):
        with pytest.raises(NotImplementedError, match="symmetry=False"):
            _h2_crystal([[1.0, 2.0, 2.0]] * 2, symmetry=True)

    def test_a_vector_along_z_is_the_scalar_start(self, along_z):
        atoms = _h2_crystal([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], symmetry=False)
        assert atoms.get_potential_energy() == pytest.approx(along_z, abs=1e-9)

    # The magnetic group of a direction with all three components nonzero is 2 or 4 operations;
    # with it on, the converged state sits 1.7e-6 eV above (its moment 1.999997): so that
    # case runs with `symmetry=False` only (open: the constrained state is not the collinear one).
    @pytest.mark.parametrize(
        ("direction", "symmetry"),
        [([1.0, 0.0, 0.0], False), ([1.0, 0.0, 0.0], True), ([1.0, 1.0, 0.0], True),
         ([0.3, 0.0, 1.0], True), ([1.0, 2.0, 2.0], False)],
    )
    def test_every_start_direction_reaches_the_same_state(self, along_z, direction, symmetry):
        atoms = _h2_crystal([direction, direction], symmetry=symmetry)
        snapshot = atoms.calc.result.snapshot()
        assert snapshot["converged"] and snapshot["spinor"]
        assert atoms.get_potential_energy() == pytest.approx(along_z, abs=1e-7)
        assert snapshot["magnetic_moment"] == pytest.approx(2.0, abs=0.01)


def _cuh(charge=0, moments=None, **options):
    """CuH on ``lda-fr`` with a Cu 3d Hubbard shell at ``U = 0`` (the reference of the response)."""
    atoms = Atoms("CuH", positions=[[4.0, 4.0, 3.25], [4.0, 4.0, 4.75]], cell=[8.0] * 3, pbc=False)
    if moments is not None:
        atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(
        method="dft", xc="lda", paw_dataset="lda-fr", basis=SZ, grid_spacing=0.35,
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

    def test_a_fractional_spinor_state_refuses_forces_by_name(self):
        atoms = _cuh(smearing={"method": "fermi-dirac", "width": 0.3})
        with pytest.raises(NotImplementedError, match="integer-occupation"):
            atoms.get_forces()

    def test_a_magnetic_cation_has_two_spin_channels_and_a_j(self):
        # A Fermi-Dirac filling is time-reversal symmetric: the magnetic state is the noncollinear start's.
        atoms = _cuh(charge=1, moments=[[0.36, 0.48, 0.8], [0.0] * 3])
        resp = atoms.calc.hubbard_response(alphas=(0.05,))
        assert resp.channels == 2 and resp.j_response is not None

    def test_other_smearings_and_noncollinear_starts_refuse_by_name(self):
        atoms = Atoms("CuH", positions=[[4.0, 4.0, 3.25], [4.0, 4.0, 4.75]], cell=[8.0] * 3)
        atoms.calc = Mandacaru(method="dft", xc="lda", paw_dataset="lda-fr", basis=SZ, grid_spacing=0.35,
                               smearing={"method": "gaussian", "width": 0.1}, trace=False)
        with pytest.raises(NotImplementedError, match="Fermi-Dirac"):
            atoms.get_potential_energy()
        atoms.set_initial_magnetic_moments([[0.0, 0.0, 1.0], [0.0] * 3])
        atoms.calc = Mandacaru(method="dft", xc="lda", basis=SZ, grid_spacing=0.35, trace=False,
                               smearing={"method": "fermi-dirac", "width": 0.1})
        with pytest.raises(NotImplementedError, match="noncollinear start"):
            atoms.get_potential_energy()
