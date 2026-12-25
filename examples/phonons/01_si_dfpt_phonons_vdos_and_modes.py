"""All-electron NAO-AE DFPT phonons, VDOS, thermodynamics, and normal-mode export on diamond Si.

Demonstrates:
1. Ground-state NAO-AE DFT on diamond silicon.
2. All-electron DFPT on a 2x2x2 q-mesh -> exact real-space IFCs -> dispersion & VDOS.
3. Gaussian and Blochl linear-tetrahedron VDOS + Debye temperature + harmonic thermodynamics.
4. Normal-mode visualization of the zone-center optical mode and X-point acoustic mode:
   - Animation trajectory (`.traj` and `.axsf`),
   - Fixed equilibrium geometry with velocity/displacement arrows (`.extxyz` and `.xsf`).
"""

from pathlib import Path

from ase.build import bulk
import numpy as np

from mandacaru import Mandacaru

out_dir = Path("si_dfpt_output")
out_dir.mkdir(exist_ok=True)

si = bulk("Si", "diamond", a=5.43)
calc = Mandacaru(
    method="dft",
    xc="lda",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
    kpts={"size": (2, 2, 2), "gamma": True},
    symmetry=False,
    txt=str(out_dir / "output.txt"),
)
si.calc = calc

energy = si.get_potential_energy()
print(f"Diamond Si ground-state energy: {energy:.6f} eV")

q_path = [
    (0.0, 0.0, 0.0),   # Gamma
    (0.25, 0.0, 0.25),
    (0.5, 0.0, 0.5),   # X
    (0.5, 0.25, 0.75), # W
    (0.5, 0.5, 0.5),   # L
    (0.0, 0.0, 0.0),   # Gamma
]

dfpt = calc.get_dfpt_phonons(
    q_mesh=(2, 2, 2),
    q_path=q_path,
    compute_vdos=True,
    vdos_q_mesh=(6, 6, 6),
    vdos_method="gaussian",
    vdos_width_cm1=12.0,
    temperatures_k=(100.0, 300.0, 600.0),
)

gamma_freqs = dfpt.q_points[0]["frequencies_cm1"]
print("Gamma DFPT frequencies (cm^-1):", np.round(gamma_freqs, 2))
print("X-point DFPT frequencies (cm^-1):", np.round(dfpt.dispersion_cm1[2], 2))

vdos_g = dfpt.vdos
vdos_t = dfpt.vdos_on_mesh(q_mesh=(6, 6, 6), method="tetrahedron", temperatures_k=(100.0, 300.0))
print(f"VDOS integral (Gaussian):    {vdos_g.integrated_dos[-1]:.3f} (expected 6.000)")
print(f"VDOS integral (Tetrahedron): {vdos_t.integrated_dos[-1]:.3f} (expected 6.000)")
print(f"Debye temperature Theta_D:   {vdos_g.debye_temperature_k:.1f} K")
for th in vdos_g.thermodynamics:
    print(
        f"  T={th['temperature_k']:5.0f} K: ZPE={th['zero_point_energy_ev']:.4f} eV, "
        f"F_vib={th['free_energy_ev']:.4f} eV, C_v={th['heat_capacity_ev_per_k']*1e3:.4f} meV/K"
    )

# Export Gamma optical mode (mode 5) as animation trajectory and static displacement/velocity arrows
dfpt.export_normal_mode(
    out_dir / "si_gamma_optical.traj",
    mode_index=5,
    q_point=(0.0, 0.0, 0.0),
    style="trajectory",
    amplitude=0.20,
    n_frames=24,
    supercell=(2, 2, 2),
)
dfpt.export_normal_mode(
    out_dir / "si_gamma_optical.axsf",
    mode_index=5,
    q_point=(0.0, 0.0, 0.0),
    style="trajectory",
    amplitude=0.20,
    n_frames=24,
    supercell=(2, 2, 2),
)
dfpt.export_normal_mode(
    out_dir / "si_gamma_optical_vectors.extxyz",
    mode_index=5,
    q_point=(0.0, 0.0, 0.0),
    style="vectors",
    amplitude=0.25,
    supercell=(2, 2, 2),
    vector_scale="velocity_ang_fs",
)
dfpt.export_normal_mode(
    out_dir / "si_x_acoustic_vectors.xsf",
    mode_index=0,
    q_point=(0.5, 0.0, 0.5),
    style="vectors",
    amplitude=0.25,
    supercell=(2, 2, 2),
    vector_scale="displacement",
)

vdos_g.plot(path=out_dir / "si_vdos.png")
calc.close()
print(f"Exported trajectories, vector files, and VDOS plot to {out_dir.resolve()}")
