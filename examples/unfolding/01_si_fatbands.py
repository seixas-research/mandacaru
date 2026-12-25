"""Bulk Silicon: Fatbands (s/p orbital-projected band structure).

Computes Löwdin-projected fatbands along the L-Gamma-X high-symmetry path of
bulk Si, checks the orbital weight sum rule, and plots the 3s and 3p projected
bands.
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

fb = si.calc.get_fatbands(path="LGX", npoints=48)
w_s = fb.project(l="s", spin=0)
w_p = fb.project(l="p", spin=0)
print(f"Fatband weight sum max deviation from 1.0: {np.max(np.abs(w_s + w_p - 1.0)):.2e}")

x, sp_x, labels = fb.bandpath.get_linear_kpoint_axis()
e_rel = fb.energies[0] - fb.fermi_level

fig, ax = plt.subplots(figsize=(7, 4.6))
for b in range(fb.energies.shape[2]):
    ax.plot(x, e_rel[:, b], color="#cccccc", lw=0.8, zorder=1)
    ax.scatter(
        x,
        e_rel[:, b],
        s=45 * w_s[:, b],
        color="#1f77b4",
        alpha=0.65,
        label="Si 3s" if b == 0 else None,
        zorder=2,
    )
    ax.scatter(
        x,
        e_rel[:, b],
        s=45 * w_p[:, b],
        color="#d62728",
        alpha=0.65,
        label="Si 3p" if b == 0 else None,
        zorder=3,
    )

for sx in sp_x:
    ax.axvline(sx, color="#888888", lw=0.7, ls=":")
ax.axhline(0.0, color="#444444", lw=0.8, ls="--")
ax.set_xticks(sp_x)
ax.set_xticklabels(labels)
ax.set_xlim(x[0], x[-1])
ax.set_ylim(-13.0, 8.0)
ax.set_ylabel(r"$E - E_F$ (eV)")
ax.set_title("Bulk Si: Orbital-Projected Fatbands (PBE)")
ax.legend(loc="upper right")
plt.tight_layout()
out_png = os.path.join(DATA, "si_fatbands.png")
plt.savefig(out_png, dpi=150)
plt.close(fig)
print(f"Saved fatbands plot to {out_png}")
