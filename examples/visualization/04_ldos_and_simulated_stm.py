"""Real-space energy-windowed LDOS and Tersoff-Hamann simulated STM on monolayer graphene.

Evaluates:
1. 3D energy-windowed Local Density of States (LDOS) around the Fermi level and exports
   it to a Gaussian ``.cube`` volumetric file in ``data/``.
2. Constant-height and constant-current Tersoff-Hamann STM images at V_bias = -0.5 V
   (filled states) and +0.5 V (empty states), saved as PNG and NPZ under ``data/``.
"""

from __future__ import annotations

import os
import numpy as np
from ase import Atoms

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

a, vacuum = 2.46, 10.0
graphene = Atoms(
    "C2",
    scaled_positions=[[1.0 / 3.0, 1.0 / 3.0, 0.5], [2.0 / 3.0, 2.0 / 3.0, 0.5]],
    cell=[[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, vacuum]],
    pbc=True,
)
graphene.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
    kpts={"size": (6, 6, 1), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.05},
    txt=os.path.join(DATA, "graphene_ldos_stm.txt"),
)
graphene.get_potential_energy()

# 1. 3D energy-windowed LDOS in [-1.0, +1.0] eV around E_F
ldos = graphene.calc.get_ldos(
    -1.0, 1.0, shape=(24, 24, 24), fermi_referenced=True, smearing="gaussian", smearing_width=0.05,
)
cube_path = ldos.write(os.path.join(DATA, "graphene_ldos.cube"))
print(f"LDOS integrated states in [-1, +1] eV: {ldos.integrated_states:.4f} | wrote {cube_path}")

# 2. Constant-height and constant-current simulated STM images
stm_ch = graphene.calc.get_stm(bias_v=-0.5, grid_xy=(32, 32), mode="constant_height", z_ang=2.0)
stm_cc = graphene.calc.get_stm(
    bias_v=+0.5, grid_xy=(32, 32), mode="constant_current", isovalue=1e-4, z_min_ang=0.8, z_max_ang=3.5,
)

ch_png = os.path.join(DATA, "graphene_stm_constant_height.png")
cc_png = os.path.join(DATA, "graphene_stm_constant_current.png")
stm_ch.plot(path=ch_png)
stm_cc.plot(path=cc_png)
stm_ch.save_npz(os.path.join(DATA, "graphene_stm_constant_height.npz"))
print(f"Constant-height STM (-0.5 V): range [{stm_ch.image.min():.3e}, {stm_ch.image.max():.3e}] {stm_ch.image_units}")
print(f"Constant-current STM (+0.5 V): height range [{stm_cc.image.min():.3f}, {stm_cc.image.max():.3f}] {stm_cc.image_units}")
print(f"Saved STM figures to {ch_png} and {cc_png}")
graphene.calc.close()
