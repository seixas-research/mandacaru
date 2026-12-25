"""Molecular NAO-AE normal-mode visualization on H2O (animation trajectories and velocity arrows).

Demonstrates:
1. Molecular NAO-AE DFT IR/Raman calculation on water (using default multigrid V-cycle on L2).
2. Exporting a chosen normal mode (symmetric bend and O-H stretch) as:
   - Multi-frame oscillating trajectories (`.traj` and `.axsf`),
   - Fixed equilibrium geometries with velocity/displacement arrows (`.extxyz` and `.xsf`).
"""

from pathlib import Path

from ase.build import molecule
import numpy as np

from mandacaru import Mandacaru

out_dir = Path("h2o_modes_output")
out_dir.mkdir(exist_ok=True)

h2o = molecule("H2O")
calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 1},
    txt=str(out_dir / "output.txt"),
)
h2o.calc = calc

energy = h2o.get_potential_energy()
spec = calc.get_ir_raman_spectrum(compute_raman=False)
freqs = np.asarray(spec.modes["frequencies_cm1"])
print(f"H2O energy: {energy:.6f} eV")
print("Vibrational frequencies (cm^-1):", np.round(freqs, 1))

# Mode 6: H-O-H bend (~1600 cm^-1); Mode 8: asymmetric O-H stretch (~3800 cm^-1)
for label, idx in [("bend", 6), ("asym_stretch", 8)]:
    spec.export_normal_mode(
        out_dir / f"h2o_{label}.traj",
        mode_index=idx,
        style="trajectory",
        amplitude=0.25,
        n_frames=24,
    )
    spec.export_normal_mode(
        out_dir / f"h2o_{label}.axsf",
        mode_index=idx,
        style="trajectory",
        amplitude=0.25,
        n_frames=24,
    )
    spec.export_normal_mode(
        out_dir / f"h2o_{label}_vectors.extxyz",
        mode_index=idx,
        style="vectors",
        amplitude=0.30,
        vector_scale="velocity_ang_fs",
    )
    spec.export_normal_mode(
        out_dir / f"h2o_{label}_vectors.xsf",
        mode_index=idx,
        style="vectors",
        amplitude=0.30,
        vector_scale="displacement",
    )

calc.close()
print(f"Exported H2O normal-mode animations and static vector illustrations to {out_dir.resolve()}")
