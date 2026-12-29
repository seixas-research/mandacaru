"""Python end-to-end tests for Born effective charges (NAO-AE & quantum), crystal elastic constants,
IR/Raman spectroscopy with Non-Analytical Correction (NAC), real-space LDOS, and simulated STM."""

from __future__ import annotations

from ase import Atoms
from ase.build import molecule
from ase.io import read as ase_read
import matplotlib
import numpy as np

matplotlib.use("Agg")

from mandacaru import Mandacaru


def _nao_ae_sz():
    return {
        "name": "NAO-AE",
        "size": "SZ",
        "integration_level": 0,
        "points": 600,
        "onset": 2.1,
        "width": 1.1,
    }


def _mgo_atoms():
    a = 4.212
    h = 0.5 * a
    return Atoms(
        symbols=["Mg", "O"],
        positions=[[0.0, 0.0, 0.0], [h, h, h]],
        cell=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        pbc=[True, True, True],
    )


def _bn_atoms():
    a = 3.615
    h = 0.5 * a
    q = 0.25 * a
    return Atoms(
        symbols=["B", "N"],
        positions=[[0.0, 0.0, 0.0], [q, q, q]],
        cell=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        pbc=[True, True, True],
    )


def test_born_effective_charges_molecular_periodic_and_quantum():
    # 1. Molecular NAO-AE H2O (dipole derivative + finite-field force)
    h2o = Atoms(
        symbols=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]],
    )
    h2o.center(vacuum=3.5)
    calc_mol = Mandacaru(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        grid_spacing=0.8,
        parallelization={"threads": 4},
        resources={"memory_limit_bytes": 1 << 30},
    )
    h2o.calc = calc_mol
    h2o.get_potential_energy()
    z_dip = calc_mol.get_born_effective_charges(method="dipole_derivative", acoustic_sum_rule="impose")
    z_ff = calc_mol.get_born_effective_charges(method="finite_field_force", acoustic_sum_rule="impose")
    assert z_dip["charges"].shape == (3, 3, 3)
    assert z_dip["sum_rule"]["residual"] < 0.05
    assert np.max(np.abs(z_dip["corrected"].sum(axis=0))) < 1e-12
    assert np.allclose(z_dip["charges"], z_ff["charges"], atol=3e-2)

    # 2. Periodic NAO-AE MgO (Berry phase, insulating crystal -> zero smearing)
    mgo = _mgo_atoms()
    calc_mgo = Mandacaru(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        kpts={"size": (2, 2, 2), "gamma": True},
        periodic_scf_options={"width_ha": 0.0},
        parallelization={"threads": 4},
        resources={"memory_limit_bytes": 1 << 30},
    )
    mgo.calc = calc_mgo
    mgo.get_potential_energy()
    z_mgo = calc_mgo.get_born_effective_charges(kpts=(2, 2, 2), acoustic_sum_rule="impose")
    assert z_mgo["charges"].shape == (2, 3, 3)
    assert z_mgo["charges"][0, 0, 0] > 1.2 and z_mgo["charges"][1, 0, 0] < -1.2
    assert np.max(np.abs(z_mgo["corrected"].sum(axis=0))) < 1e-12

    # 3. Variational quantum VQE on polar LiH
    lih = Atoms(symbols=["Li", "H"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.595]])
    lih.center(vacuum=3.5)
    calc_vqe = Mandacaru(
        method="vqe",
        basis=_nao_ae_sz(),
        active_space={"frozen": "auto", "orbitals": 2},
        grid_spacing=0.8,
        optimizer={"method": "BFGS", "maxiter": 150, "tol": 1e-9},
        parallelization={"threads": 4},
        resources={"memory_limit_bytes": 512 << 20},
    )
    lih.calc = calc_vqe
    lih.get_potential_energy()
    z_q = calc_vqe.get_born_effective_charges(method="dipole_derivative", acoustic_sum_rule="impose")
    assert z_q["solver"] == "vqe"
    assert z_q["charges"].shape == (2, 3, 3)
    assert z_q["sum_rule"]["residual"] < 0.05
    assert z_q["charges"][0, 0, 0] > 0.3 and z_q["charges"][1, 0, 0] < -0.3


def test_elastic_constants_periodic_nao_ae_mgo():
    mgo = _mgo_atoms()
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        kpts={"size": (2, 2, 2), "gamma": True},
        parallelization={"threads": 4},
        resources={"memory_limit_bytes": 1 << 30},
    )
    mgo.calc = calc
    mgo.get_potential_energy()
    el = calc.get_elastic_constants(method="stress_strain", convention="lagrangian", strains=(0.005,))
    assert el.space_group_number == 225
    assert el.crystal_system == "cubic"
    assert el.strain_directions.shape == (2, 6)
    assert el.stability["stable"] is True
    assert np.allclose(el.stiffness_gpa, el.stiffness_gpa.T, atol=1e-8)
    assert el.moduli_gpa["bulk_hill"] > 80.0
    assert el.moduli_gpa["shear_hill"] > 30.0


def test_ir_raman_spectroscopy_with_nac_periodic_bn():
    bn = _bn_atoms()
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        kpts={"size": (2, 2, 2), "gamma": True},
        parallelization={"threads": 4},
        resources={"memory_limit_bytes": 1 << 30},
    )
    bn.calc = calc
    bn.get_potential_energy()
    spec_to = calc.get_ir_raman_spectrum(compute_raman=True, nac=False, kpts=(2, 2, 2))
    assert not spec_to.modes["nac_applied"]
    spec_nac = spec_to.with_nac(q_direction=(0.0, 0.0, 1.0))
    assert spec_nac.modes["nac_applied"]
    f_to = spec_nac.modes["frequencies_cm1"][3]
    f_lo = spec_nac.modes["frequencies_cm1"][5]
    assert f_lo > f_to + 100.0
    assert spec_nac.raman is not None and spec_nac.raman[5]["activity_ang4_amu"] > 0.1
    grid = np.linspace(0.0, 2000.0, 200)
    ir_curve = spec_nac.ir_spectrum(grid, width_cm1=20.0, broadening="lorentzian")
    ram_curve = spec_nac.raman_spectrum(grid, width_cm1=20.0, broadening="gaussian")
    assert ir_curve.shape == (200,) and ir_curve.max() > 0.0
    assert ram_curve.shape == (200,) and ram_curve.max() > 0.0


def test_ldos_volumetric_export_and_stm_simulation(tmp_path):
    slab = Atoms(
        symbols=["Li", "H"],
        positions=[[0.0, 0.0, 1.05], [1.85, 1.85, 1.05]],
        cell=[[3.7, 0.0, 0.0], [0.0, 3.7, 0.0], [0.0, 0.0, 6.4]],
        pbc=[True, True, True],
    )
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis=_nao_ae_sz(),
        kpts={"size": (2, 2, 1), "gamma": True},
        parallelization={"threads": 4},
        resources={"memory_limit_bytes": 1 << 30},
    )
    slab.calc = calc
    slab.get_potential_energy()

    # 1. Energy-windowed 3D LDOS + .cube and .xsf export
    ldos = calc.get_ldos(-10.0, 1.0, shape=(8, 8, 10), smearing="gaussian", smearing_width=0.2)
    assert ldos.total.shape == (8, 8, 10)
    assert ldos.integrated_states > 0.5
    cube_file = tmp_path / "slab_ldos.cube"
    xsf_file = tmp_path / "slab_ldos.xsf"
    ldos.write(cube_file)
    ldos.write(xsf_file)
    assert cube_file.is_file() and xsf_file.is_file()
    assert "CRYSTAL" in xsf_file.read_text(encoding="utf-8")

    # 2. Constant-height & Constant-current STM + CSV/NPZ/JSON export + Matplotlib plot
    stm_ch = calc.get_stm(-6.0, grid_xy=(6, 6), mode="constant_height", z_ang=1.2)
    assert stm_ch.mode == "constant_height" and stm_ch.image.shape == (6, 6)
    iso = 0.25 * float(stm_ch.image.max())
    stm_cc = calc.get_stm(
        -6.0,
        grid_xy=(6, 6),
        mode="constant_current",
        isovalue=iso,
        z_min_ang=0.3,
        z_max_ang=3.0,
        nz=10,
    )
    assert stm_cc.mode == "constant_current" and stm_cc.image.shape == (6, 6)
    csv_path = tmp_path / "stm.csv"
    npz_path = tmp_path / "stm.npz"
    json_path = tmp_path / "stm.json"
    png_path = tmp_path / "stm.png"
    stm_cc.save_csv(csv_path)
    stm_cc.save_npz(npz_path)
    stm_cc.save_json(json_path)
    fig, _ = stm_cc.plot(path=png_path)
    assert csv_path.is_file() and npz_path.is_file() and json_path.is_file() and png_path.is_file()
    matplotlib.pyplot.close(fig)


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
