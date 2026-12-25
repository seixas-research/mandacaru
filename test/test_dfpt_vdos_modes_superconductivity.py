"""End-to-end tests for NAO-AE DFPT, VDOS, normal-mode visualization, Migdal-Eliashberg & BCS
superconductivity, multigrid V-cycle L2 default (with CUDA compatibility), and RI-V + DF guards."""

from __future__ import annotations

import ase
from ase.build import bulk, molecule
from ase.io import read as ase_read
import numpy as np
import pytest

import mandacaru
from mandacaru import Mandacaru, approximate_bcs, solve_eliashberg


def test_standalone_eliashberg_weak_and_strong_coupling(tmp_path):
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


def test_h2o_normal_mode_trajectory_and_static_vectors(tmp_path):
    h2o = molecule("H2O")
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        txt=str(tmp_path / "h2o.txt"),
    )
    h2o.calc = calc
    try:
        h2o.get_potential_energy()
        spec = calc.get_ir_raman_spectrum(compute_raman=False)
        traj_path = tmp_path / "h2o_bend.traj"
        axsf_path = tmp_path / "h2o_bend.axsf"
        vec_path = tmp_path / "h2o_bend_vec.extxyz"
        xsf_path = tmp_path / "h2o_bend_vec.xsf"

        raw_t = spec.export_normal_mode(traj_path, mode_index=6, style="trajectory", amplitude=0.2, n_frames=16)
        spec.export_normal_mode(axsf_path, mode_index=6, style="trajectory", amplitude=0.2, n_frames=16)
        raw_v = spec.export_normal_mode(vec_path, mode_index=6, style="vectors", amplitude=0.25, vector_scale="velocity_ang_fs")
        spec.export_normal_mode(xsf_path, mode_index=6, style="vectors", amplitude=0.25, vector_scale="displacement")

        frames = ase_read(str(traj_path), index=":")
        assert len(frames) == 16
        assert frames[0].get_velocities().shape == (3, 3)
        assert "ANIMSTEPS 16" in axsf_path.read_text(encoding="utf-8")

        static_atoms = ase_read(str(vec_path))
        assert np.allclose(static_atoms.positions, h2o.positions, atol=1e-5)
        assert np.linalg.norm(static_atoms.get_velocities()) > 0.0
        assert raw_v["vectors"].shape == (3, 3)
        assert "ATOMS" in xsf_path.read_text(encoding="utf-8")
        assert raw_t["period_fs"] > 0.0
    finally:
        calc.close()


def test_h2_crystal_dfpt_vdos_and_finite_q_mode_export(tmp_path):
    h2 = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.76, 0.0, 0.0]], cell=[3.2, 3.2, 3.2], pbc=True)
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        kpts={"size": (2, 2, 2), "gamma": True},
        symmetry=False,
        txt=str(tmp_path / "h2_dfpt.txt"),
    )
    h2.calc = calc
    try:
        h2.get_potential_energy()
        dfpt = calc.get_dfpt_phonons(
            q_mesh=(2, 1, 1),
            q_path=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
            compute_vdos=True,
            vdos_q_mesh=(4, 4, 4),
            vdos_method="gaussian",
            vdos_width_cm1=25.0,
            vdos_f_min_cm1=-600.0,
            temperatures_k=(100.0, 300.0),
        )
        assert all(q["all_converged"] for q in dfpt.q_points)
        assert dfpt.dispersion_cm1.shape == (2, 6)
        # H-H stretch optical mode is high frequency (> 2000 cm^-1)
        assert dfpt.dispersion_cm1[0, 5] > 2000.0
        assert dfpt.vdos is not None
        assert abs(dfpt.vdos.integrated_dos[-1] - 6.0) < 0.15

        # Tetrahedron VDOS re-evaluated directly from IFCs (no extra DFT/DFPT)
        vdos_tet = dfpt.vdos_on_mesh(q_mesh=(4, 4, 4), method="tetrahedron", f_min_cm1=-600.0)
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


def test_multigrid_vcycle_default_on_l2_molecule(tmp_path):
    # Molecular L2 default ("auto" -> vcycle) matches explicit "off" to < 1e-6 eV
    h2o = molecule("H2O")
    c_auto = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 2},
        txt=str(tmp_path / "h2o_l2_auto.txt"),
    )
    c_off = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 2},
        scf_options={"multigrid_scf": "off"},
        txt=str(tmp_path / "h2o_l2_off.txt"),
    )
    try:
        h2o.calc = c_auto
        e_auto = h2o.get_potential_energy()
        h2o.calc = c_off
        e_off = h2o.get_potential_energy()
        assert abs(e_auto - e_off) < 1e-6
    finally:
        c_auto.close()
        c_off.close()


def test_multigrid_vcycle_default_on_l2_crystal(tmp_path):
    # Periodic L2 default ("auto" -> vcycle, CUDA-compatible) matches explicit "off"
    si = bulk("Si", "diamond", a=5.43)
    p_auto = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 2},
        kpts={"size": (2, 2, 2), "gamma": True},
        symmetry=False,
        txt=str(tmp_path / "si_l2_auto.txt"),
    )
    p_off = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 2},
        kpts={"size": (2, 2, 2), "gamma": True},
        symmetry=False,
        periodic_scf_options={"multigrid_scf": "off"},
        txt=str(tmp_path / "si_l2_off.txt"),
    )
    try:
        si.calc = p_auto
        ep_auto = si.get_potential_energy()
        si.calc = p_off
        ep_off = si.get_potential_energy()
        assert abs(ep_auto - ep_off) < 1e-6
    finally:
        p_auto.close()
        p_off.close()


def test_periodic_nao_ae_quantum_refuses_ri_v_instead_of_ignoring(tmp_path):
    h_chain = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], cell=[3.0, 3.0, 3.0], pbc=True)
    calc = Mandacaru(
        method="vqe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        two_body={"method": "ri-v"},
        kpts={"size": (1, 1, 1), "gamma": True},
        txt=str(tmp_path / "refuse_riv.txt"),
    )
    h_chain.calc = calc
    try:
        with pytest.raises(NotImplementedError, match="two_body"):
            h_chain.get_potential_energy()
    finally:
        calc.close()
