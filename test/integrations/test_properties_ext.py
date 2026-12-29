"""NAO-AE DFPT through ``Mandacaru``: phonons, VDOS, finite-q normal modes, superconductivity, and
the Migdal-Eliashberg and BCS solvers on their own."""

from __future__ import annotations

import ase
from ase.io import read as ase_read
import numpy as np
import pytest

from mandacaru import Mandacaru, approximate_bcs, solve_eliashberg


def test_standalone_eliashberg_weak_and_strong_coupling():
    # 1. Weak-coupling Einstein model: 2*Delta_0 / (k_B T_c) -> 3.53
    w = np.linspace(0.0, 40.0, 400)
    a2f_weak = 1.0 * np.exp(-0.5 * ((w - 20.0) / 1.5) ** 2)
    a2f_weak[0] = 0.0
    weak = solve_eliashberg(w, a2f_weak, dos_ef_per_spin_ev=0.5, mu_star=0.05, debye_temperature_k=300.0)
    assert 0.15 < weak.lambda_ep < 0.6
    assert weak.tc_eliashberg_k > 0.0
    assert abs(weak.eliashberg["gap_ratio_2delta_kbtc"] - 3.53) < 0.25

    # 2. Strong-coupling Pb-like spectrum: 2*Delta_0 / (k_B T_c) > 4.0 and tunneling peak
    w_pb = np.linspace(0.0, 12.0, 300)
    a2f_pb = 1.25 * np.exp(-0.5 * ((w_pb - 4.4) / 0.7) ** 2) + 0.95 * np.exp(-0.5 * ((w_pb - 8.5) / 0.8) ** 2)
    a2f_pb[0] = 0.0
    pb = solve_eliashberg(
        w_pb,
        a2f_pb,
        dos_ef_per_spin_ev=0.25,
        mu_star=0.10,
        debye_temperature_k=105.0,
        cell_volume_bohr3=205.0,
        fermi_velocity_ang_fs=18.3,
        fermi_bandwidth_ev=9.5,
    )
    assert pb.lambda_ep > 1.0
    assert 5.0 < pb.tc_eliashberg_k < 10.0
    assert pb.eliashberg["gap_ratio_2delta_kbtc"] > 4.0
    assert pb.eliashberg["real_axis"] is not None
    ra = pb.eliashberg["real_axis"]
    assert ra["gap_edge_mev"] > 0.8
    assert np.max(ra["tunneling_dos"]) > 2.0
    assert pb.bcs["critical_field_tesla"] > 0.0
    assert pb.bcs["coherence_length_nm"] > 0.0
    assert 0.05 < pb.bcs["morel_anderson_mu_star"] < 0.25

    # Standalone BCS parameter helper
    bcs = approximate_bcs(0.25, 0.43, 0.10, 428.0, cell_volume_bohr3=112.0, fermi_velocity_ang_fs=20.2)
    assert abs(bcs["bcs_gap_ratio"] - 3.527753) < 1e-4
    assert abs(bcs["specific_heat_jump_ratio"] - 1.42613) < 1e-4
    assert bcs["tc_bcs_bare_k"] > bcs["tc_bcs_renormalized_k"] > 0.0


def test_h2_crystal_dfpt_vdos_and_finite_q_mode_export(tmp_path):
    h2 = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.76, 0.0, 0.0]], cell=[3.2, 3.2, 3.2], pbc=True)
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        kpts={"size": (2, 1, 1), "gamma": True},
        symmetry=False,
        txt=str(tmp_path / "h2_dfpt.txt"),
    )
    h2.calc = calc
    try:
        h2.get_potential_energy()
        dfpt = calc.get_dfpt_phonons(
            q_mesh=(2, 1, 1),
            dfpt_tolerance=1e-4,
            q_path=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
            compute_vdos=True,
            vdos_q_mesh=(4, 4, 4),
            vdos_method="gaussian",
            vdos_width_cm1=25.0,
            temperatures_k=(100.0, 300.0),
        )
        assert all(q["all_converged"] for q in dfpt.q_points)
        assert dfpt.dispersion_cm1.shape == (2, 6)
        # H-H stretch optical mode is high frequency (> 2000 cm^-1)
        assert dfpt.dispersion_cm1[0, 5] > 2000.0
        assert dfpt.vdos is not None
        # The default window holds every mode, the imaginary librations of this compressed bond
        # included (they are physical at 0.76 A, so no stability is asserted): 3 N_atoms states.
        assert abs(dfpt.vdos.integrated_dos[-1] - 6.0) < 0.15

        # Tetrahedron VDOS re-evaluated directly from IFCs (no extra DFT/DFPT)
        vdos_tet = dfpt.vdos_on_mesh(q_mesh=(4, 4, 4), method="tetrahedron")
        assert vdos_tet.method == "tetrahedron"
        assert abs(vdos_tet.integrated_dos[-1] - 6.0) < 0.25

        # Finite-q (0.5, 0, 0) normal-mode supercell trajectory & static vector export
        traj_path = tmp_path / "h2_qhalf.traj"
        xsf_path = tmp_path / "h2_qhalf.xsf"
        dfpt.export_normal_mode(traj_path, mode_index=5, q_point=(0.5, 0.0, 0.0), style="trajectory", supercell=(2, 1, 1), n_frames=12)
        dfpt.export_normal_mode(xsf_path, mode_index=5, q_point=(0.5, 0.0, 0.0), style="vectors", supercell=(2, 1, 1), vector_scale="displacement")
        frames = ase_read(str(traj_path), index=":")
        assert len(frames) == 12
        assert len(frames[0]) == 4  # 2x1x1 supercell of 2-atom primitive cell
        assert "CRYSTAL" in xsf_path.read_text(encoding="utf-8")
    finally:
        calc.close()


def test_hydrogen_chain_dfpt_q_and_minus_q_agree(tmp_path):
    # Four k-points: the converged mesh holds k and -k as one point, and a phonon at q = 1/4 needs
    # both. Time reversal gives Phi(-q) = Phi(q)*, so the spectra at q and -q are the same.
    chain = ase.Atoms("H", cell=[1.2, 4.0, 4.0], pbc=True)
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        kpts={"size": (4, 1, 1), "gamma": True},
        symmetry=False,
        smearing=("fermi-dirac", 0.5),
        txt=str(tmp_path / "chain_q.txt"),
    )
    chain.calc = calc
    try:
        chain.get_potential_energy()
        dfpt = calc.get_dfpt_phonons(q_mesh=(4, 1, 1), compute_vdos=False)
    finally:
        calc.close()
    q = dfpt.q_points
    assert all(point["all_converged"] for point in q)
    np.testing.assert_allclose(q[3]["frequencies_cm1"], q[1]["frequencies_cm1"], rtol=0.0, atol=0.5)
    phi_r = dfpt.force_constants["phi_r"]  # real-space force constants: Phi(-R) = Phi(R)^T
    np.testing.assert_allclose(phi_r[3], phi_r[1].T, rtol=0.0, atol=1e-5)
    # One electron per cell: the chain dimerizes (2 k_F is the zone boundary), x being the chain.
    assert q[2]["frequencies_cm1"][0] < -1000.0


@pytest.fixture(scope="module")
def he_gamma_mesh_phonons(tmp_path_factory):
    """DFPT of a helium crystal on the single k-point Gamma, q = 1/2 being off that mesh, per precision."""
    done = {}

    def run(precision):
        if precision not in done:
            helium = ase.Atoms("He", cell=[2.0, 2.0, 2.0], pbc=True)
            calc = Mandacaru(
                method="dft",
                xc="lda",
                precision=precision,
                basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
                kpts={"size": (1, 1, 1), "gamma": True},
                symmetry=False,
                txt=str(tmp_path_factory.mktemp("he_off_mesh") / f"{precision}.txt"),
            )
            helium.calc = calc
            try:
                helium.get_potential_energy()
                done[precision] = calc.get_dfpt_phonons(q_mesh=(2, 1, 1), dfpt_tolerance=1e-4, compute_vdos=False)
            finally:
                calc.close()
        return done[precision]

    return run


def test_he_crystal_off_mesh_q_is_converged(he_gamma_mesh_phonons):
    half = he_gamma_mesh_phonons("float64").q_points[1]
    assert half["all_converged"]
    assert half["frequencies_cm1"][2] > 200.0  # the longitudinal mode of compressed helium


def test_he_crystal_off_mesh_q_float32_follows_float64(he_gamma_mesh_phonons):
    # An insulator fills its two electrons' band at k + q, wherever each precision leaves
    # the Fermi level.
    wide = he_gamma_mesh_phonons("float64").q_points[1]["frequencies_cm1"]
    narrow = he_gamma_mesh_phonons("float32").q_points[1]["frequencies_cm1"]
    assert narrow.dtype == np.float32
    np.testing.assert_allclose(narrow, wide, rtol=0.0, atol=2.0)


def _hydrogen_chain(precision, tmp_path):
    """A one-atom hydrogen chain on two k-points: small enough to run both precisions in one test."""
    chain = ase.Atoms("H", cell=[1.2, 4.0, 4.0], pbc=True)
    calc = Mandacaru(
        method="dft",
        xc="lda",
        precision=precision,
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        kpts={"size": (2, 1, 1), "gamma": True},
        symmetry=False,
        smearing=("fermi-dirac", 0.5),
        txt=str(tmp_path / f"chain_{precision}.txt"),
    )
    chain.calc = calc
    chain.get_potential_energy()
    return calc


def test_hydrogen_chain_dfpt_runs_in_float32(tmp_path):
    results = {}
    for precision in ("float64", "float32"):
        calc = _hydrogen_chain(precision, tmp_path)
        try:
            dfpt = calc.get_dfpt_phonons(q_mesh=(2, 1, 1), q_path=[(0.5, 0.0, 0.0)], vdos_q_mesh=(4, 1, 1), vdos_width_cm1=25.0)
            again = dfpt.vdos_on_mesh(q_mesh=(4, 1, 1), width_cm1=25.0)
            modes = dfpt.modes_at((0.5, 0.0, 0.0))
            dfpt.export_normal_mode(tmp_path / f"mode_{precision}.xsf", mode_index=2, q_point=(0.5, 0.0, 0.0), style="vectors", supercell=(2, 1, 1))
        finally:
            calc.close()
        results[precision] = (dfpt, again, modes)
    wide, (dfpt, again, modes) = results["float64"], results["float32"]
    for array in (dfpt.dispersion_cm1, dfpt.masses_amu, dfpt.force_constants["phi_r"], dfpt.vdos.total_dos,
                  dfpt.q_points[0]["eigenvectors_re"], again.total_dos, modes["frequencies_cm1"]):
        assert array.dtype == np.float32
    assert all(q["all_converged"] for q in dfpt.q_points)
    scale = np.max(np.abs(wide[0].dispersion_cm1))
    assert np.allclose(dfpt.dispersion_cm1, wide[0].dispersion_cm1, rtol=0.0, atol=5e-3 * scale)
    assert np.allclose(modes["frequencies_cm1"], wide[2]["frequencies_cm1"], rtol=0.0, atol=5e-3 * scale)


def test_hydrogen_chain_superconductivity_float32_follows_float64(tmp_path):
    results = {}
    for precision in ("float64", "float32"):
        chain = ase.Atoms("H", cell=[1.2, 4.0, 4.0], pbc=True)
        calc = Mandacaru(
            method="dft",
            xc="lda",
            precision=precision,
            basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
            kpts={"size": (4, 1, 1), "gamma": True},
            symmetry=False,
            smearing=("fermi-dirac", 0.5),
            txt=str(tmp_path / f"chain_{precision}.txt"),
        )
        chain.calc = calc
        try:
            chain.get_potential_energy()
            results[precision] = calc.get_superconductivity(
                q_mesh=(2, 1, 1), vdos_q_mesh=(4, 1, 1), elec_smearing_ev=1.0, min_phonon_mev=1.0,
                n_freq=100, n_temp_points=3, real_axis_points=60)
        finally:
            calc.close()
    wide, narrow = results["float64"], results["float32"]
    assert narrow.spectrum["a2f"].dtype == np.float32
    assert narrow.phonons.dispersion_cm1.dtype == np.float32
    assert abs(narrow.spectrum["dos_ef_per_spin_ev"] - wide.spectrum["dos_ef_per_spin_ev"]) < 1e-2 * wide.spectrum["dos_ef_per_spin_ev"]
    assert abs(narrow.lambda_ep - wide.lambda_ep) <= 2e-2 * wide.lambda_ep + 1e-4
    assert abs(narrow.tc_eliashberg_k - wide.tc_eliashberg_k) <= 5e-2 * wide.tc_eliashberg_k + 1e-2
