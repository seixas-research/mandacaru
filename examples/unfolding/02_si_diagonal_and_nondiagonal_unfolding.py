"""Bulk Silicon: Band Unfolding for Diagonal (2x1x1) and Non-Diagonal (Conventional FCC) Supercells.

Demonstrates exact Effective Band Structure (EBS) unfolding onto the primitive
FCC Brillouin zone for both a diagonal 2x1x1 supercell (multiplicity 2) and
the non-diagonal 8-atom conventional cubic cell (multiplicity 4, M inferred
automatically from the primitive cell).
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

prim = bulk("Si", "diamond", a=5.43)

# 1. Diagonal 2x1x1 supercell
sc_diag = prim.repeat((2, 1, 1))
sc_diag.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (1, 2, 2), "gamma": True},
)
sc_diag.get_potential_energy()
unf_diag = sc_diag.calc.get_band_unfolding(primitive_atoms=prim, path="LGX", npoints=36)
print(f"Diagonal 2x1x1 unfolding: multiplicity={unf_diag.multiplicity}, "
      f"unique K={unf_diag.n_unique_k_sc}/{len(unf_diag.bandpath.kpts)}")

# 2. Non-diagonal conventional cubic 8-atom cell (det M = 4)
sc_conv = bulk("Si", "diamond", a=5.43, cubic=True)
sc_conv.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (1, 1, 1), "gamma": True},
)
sc_conv.get_potential_energy()
unf_conv = sc_conv.calc.get_band_unfolding(primitive_atoms=prim, path="LGX", npoints=36)
print(f"Non-diagonal conv-FCC unfolding: multiplicity={unf_conv.multiplicity}, "
      f"unique K={unf_conv.n_unique_k_sc}/{len(unf_conv.bandpath.kpts)}")
print(f"Inferred supercell matrix M:\n{unf_conv.supercell_matrix}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, unf, title in [
    (ax1, unf_diag, "Diagonal 2x1x1 Supercell (M = diag(2,1,1))"),
    (ax2, unf_conv, "Non-Diagonal Conventional FCC (det M = 4)"),
]:
    x, sp_x, labels = unf.bandpath.get_linear_kpoint_axis()
    e_rel = unf.energies[0] - unf.fermi_level
    w = unf.weights[0]
    for b in range(e_rel.shape[1]):
        mask = w[:, b] > 0.05
        if np.any(mask):
            ax.scatter(x[mask], e_rel[mask, b], s=32 * w[mask, b], color="#1f77b4", alpha=0.8)
    for sx in sp_x:
        ax.axvline(sx, color="#888888", lw=0.7, ls=":")
    ax.axhline(0.0, color="#444444", lw=0.8, ls="--")
    ax.set_xticks(sp_x)
    ax.set_xticklabels(labels)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-13.0, 8.0)
    ax.set_title(title)

ax1.set_ylabel(r"$E - E_F$ (eV)")
plt.tight_layout()
out_png = os.path.join(DATA, "si_unfolding_comparison.png")
plt.savefig(out_png, dpi=150)
print(f"Saved unfolding comparison plot to {out_png}")
