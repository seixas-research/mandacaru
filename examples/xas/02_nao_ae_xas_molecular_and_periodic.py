"""All-electron NAO-AE XAS / XANES for molecules and periodic crystals.

Because NAO-AE retains explicit core orbitals, no core-hole PAW dataset generation is
needed: MOM core-hole SCF (half-core-hole ``hch1s``) and scaled-ZORA onset shifts run
directly on the all-electron basis.

1. Isolated CO molecule (C K-edge): resolves strong in-plane pi* polarization anisotropy.
2. Periodic diamond Silicon (Si K-edge): velocity-gauge XANES with Brillouin-zone sampling.
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# 1. Molecular CO C K-edge XAS (aligned along z -> pi* is x/y polarized)
co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]])
co.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0, "relativity": "scalar"},
    scf_options={"guesses": 1},
    txt=os.path.join(DATA, "co_nao_ae_xas.txt"),
)
co.get_potential_energy()
e_co = np.linspace(265.0, 310.0, 226)
xas_co = co.calc.get_xas(
    absorbing_atom=0, core_hole="hch1s", energies=e_co, broadening="gaussian", fwhm=0.8,
)
pi_idx = int(np.argmax(xas_co.sigma_x))
print(f"1. CO C K-edge (NAO-AE): pi* peak at {e_co[pi_idx]:.2f} eV, "
      f"sigma_x/sigma_z = {xas_co.sigma_x[pi_idx] / max(xas_co.sigma_z[pi_idx], 1e-12):.1e}")
co.calc.close()

# 2. Periodic diamond Si K-edge XANES
si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0, "relativity": "scalar"},
    kpts={"size": (2, 2, 2), "gamma": True},
    txt=os.path.join(DATA, "si_nao_ae_xas.txt"),
)
si.get_potential_energy()
e_si = np.linspace(1790.0, 1870.0, 161)
xas_si = si.calc.get_xas(
    absorbing_atom=0, core_hole="hch1s", energies=e_si, broadening="gaussian", fwhm=1.2,
)
print(f"2. Bulk Si K-edge (NAO-AE): {xas_si.transitions} transitions, "
      f"peak at {e_si[int(np.argmax(xas_si.sigma_iso))]:.2f} eV")
si.calc.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax1.plot(e_co, xas_co.sigma_x, color="#1f77b4", lw=1.7, label=r"$\sigma_x = \sigma_y$ ($\pi^*$)")
ax1.plot(e_co, xas_co.sigma_z, color="#d62728", lw=1.5, ls="--", label=r"$\sigma_z$ ($\sigma^*$)")
ax1.set_xlabel("Photon Energy (eV)")
ax1.set_ylabel("Cross section (arb. units)")
ax1.set_title("Molecular CO C K-edge (NAO-AE)")
ax1.legend(frameon=False)

ax2.plot(e_si, xas_si.sigma_iso, color="#2ca02c", lw=1.7)
ax2.set_xlabel("Photon Energy (eV)")
ax2.set_title("Periodic Si K-edge (NAO-AE)")

fig.tight_layout()
out_png = os.path.join(DATA, "nao_ae_xas_co_and_si.png")
fig.savefig(out_png, dpi=150)
plt.close(fig)
print(f"Saved figure to {out_png}")
