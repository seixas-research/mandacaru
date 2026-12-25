"""Silicon diamond crystal: G0W0 band structure and DOS.

Computes G0W0 quasiparticle corrections on a 2x2x2 Gamma-centered mesh,
Fourier-interpolates Delta E^QP onto the Gamma -> X -> L -> Gamma high-symmetry
path, evaluates the VBM-aligned GW Total DOS, and saves CSV data plus a
side-by-side PNG figure in ``examples/gw/data/``.
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.build import bulk
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (2, 2, 2), "gamma": True},
)
si.get_potential_energy()

# 1. G0W0 quasiparticle eigenvalues
gw = si.calc.get_gw(cutoff=1.8, bands=(4, 4), symmetry=True)

# 2. Kohn-Sham and G0W0 bands along Gamma -> X -> L -> Gamma (37 points)
bands = si.calc.get_gw_bands(gw, path="GXLG", npoints=37)
print(bands.txt)

with open(os.path.join(DATA, "si_gw_bands.csv"), "w", encoding="utf-8") as f:
    f.write(bands.csv)

# 3. GW Total DOS and PDOS on a grid around the gap (eV)
energies_ev = np.linspace(bands.vbm - 8.0, bands.cbm + 8.0, 241)
gw_dos = si.calc.get_gw_dos(gw, energies_ev, width=0.15)
with open(os.path.join(DATA, "si_gw_dos.csv"), "w", encoding="utf-8") as f:
    f.write(gw_dos.csv)

# 4. Plot KS vs G0W0 bands (each aligned at its own valence-band maximum) and the GW DOS
ks_ev = bands.ks_eigenvalues[0]
qp_ev = bands.qp_eigenvalues[0]
ks_shifted = ks_ev - np.max(ks_ev[:, 3])
qp_shifted = qp_ev - np.max(qp_ev[:, 3])
x, ticks, labels = bands.bandpath.get_linear_kpoint_axis()

fig, (ax_b, ax_d) = plt.subplots(
    1, 2, figsize=(10, 5), sharey=True, gridspec_kw={"width_ratios": [2.2, 1.0]}
)
for b in range(ks_ev.shape[1]):
    ax_b.plot(x, ks_shifted[:, b], color="#888888", lw=1.0, ls="--", label="PBE" if b == 0 else None)
    ax_b.plot(x, qp_shifted[:, b], color="#1f77b4", lw=1.6, label="G0W0" if b == 0 else None)
ax_b.axhline(0.0, color="k", lw=0.8, ls=":")
ax_b.set_xticks(ticks)
ax_b.set_xticklabels([r"$\Gamma$" if l == "G" else l for l in labels])
ax_b.set_ylabel("Energy - VBM (eV)")
ax_b.set_title("Bulk Si: PBE vs. G0W0 Bands")
ax_b.legend(loc="upper right")
ax_b.set_ylim(-8.0, 8.0)

ax_d.plot(gw_dos.total_dos.sum(axis=0), energies_ev - gw_dos.vbm, color="#1f77b4", lw=1.5, label="Total DOS")
ax_d.axhline(0.0, color="k", lw=0.8, ls=":")
ax_d.set_xlabel("DOS (states / eV)")
ax_d.set_title("G0W0 DOS")
ax_d.legend(loc="upper right")

plt.tight_layout()
out_png = os.path.join(DATA, "si_gw_bands_dos.png")
plt.savefig(out_png, dpi=150)
plt.close(fig)
print(f"Saved GW band structure + DOS plot to {out_png}")
