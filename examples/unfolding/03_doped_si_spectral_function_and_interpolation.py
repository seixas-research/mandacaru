"""Perturbed Silicon 2x1x1 Supercell: Unfolded Spectral Function A(k, E) & Interpolation.

Breaks translational symmetry in a 2x1x1 Si supercell by displacing one atom,
computes the unfolded spectral function A(k, E) along Gamma -> X both directly
on a dense path and via coarse-grid k-space spectral interpolation, and plots
both heatmaps side by side.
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
sc = prim.repeat((2, 1, 1))
# Displace atom 0 along a1 to break primitive translational symmetry.
sc.positions[0] += 0.25 * prim.cell[0]

sc.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (1, 2, 2), "gamma": True},
)
sc.get_potential_energy()

unf_dense = sc.calc.get_band_unfolding(primitive_atoms=prim, path="GX", npoints=41)
unf_coarse = sc.calc.get_band_unfolding(primitive_atoms=prim, path="GX", npoints=9)

e_grid = np.linspace(unf_dense.fermi_level - 13.0, unf_dense.fermi_level + 18.0, 280)
sf_dense = sc.calc.get_unfolded_spectral_function(unf_dense, e_grid, eta=0.25, broadening="gaussian")
sf_coarse = sc.calc.get_unfolded_spectral_function(unf_coarse, e_grid, eta=0.25, broadening="gaussian")
sf_interp = sc.calc.interpolate_unfolded_spectral_function(
    unf_coarse.bandpath.kpts, sf_coarse, unf_dense.bandpath, sigma_k=0.12
)

de = e_grid[1] - e_grid[0]
print(f"Dense  A(k=Gamma, E) integral: {np.sum(sf_dense.values[0, 0]) * de:.4f} "
      f"(sum_rule={sf_dense.sum_rule[0, 0]:.4f})")
print(f"Interp A(k=Gamma, E) integral: {np.sum(sf_interp.values[0, 0]) * de:.4f} "
      f"(sum_rule={sf_interp.sum_rule[0, 0]:.4f})")

x, sp_x, labels = unf_dense.bandpath.get_linear_kpoint_axis()
e_rel = e_grid - unf_dense.fermi_level

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, sf, title in [
    (ax1, sf_dense, "Exact Dense-Path Unfolded A(k, E)"),
    (ax2, sf_interp, "Coarse-Grid Interpolated A(k, E) (9 -> 41 pts)"),
]:
    ax.imshow(
        sf.values[0].T,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[x[0], x[-1], e_rel[0], e_rel[-1]],
    )
    ax.axhline(0.0, color="white", lw=0.8, ls="--", alpha=0.7)
    ax.set_xticks(sp_x)
    ax.set_xticklabels(labels)
    ax.set_title(title)

ax1.set_ylabel(r"$E - E_F$ (eV)")
plt.tight_layout()
out_png = os.path.join(DATA, "si_spectral_unfolding.png")
plt.savefig(out_png, dpi=150)
print(f"Saved spectral unfolding plot to {out_png}")
