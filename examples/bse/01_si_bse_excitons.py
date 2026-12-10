"""Silicon diamond crystal: Bethe-Salpeter Equation (BSE) excitons and optical spectrum.

Computes BSE singlet and triplet excitons on bulk Si (2x2x2 Gamma-centered mesh)
with crystal symmetry enabled (IBZ q-point reduction for W and point-group
symmetrization of epsilon(omega)), then compares the BSE and IPA dielectric spectra.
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

# 1. BSE singlet excitons (TDA) with symmetry enabled
bse_singlet = si.calc.get_excitations(
    num_states=6,
    approximation="tda",
    spin="singlet",
    kernel="bse",
    bands=(4, 4),
    cutoff=1.8,
    symmetry=True,
)
print("=== Bulk Si BSE Singlet Excitons ===")
print(bse_singlet.txt)

# 2. BSE triplet excitons (TDA)
bse_triplet = si.calc.get_excitations(
    num_states=4,
    approximation="tda",
    spin="triplet",
    kernel="bse",
    bands=(4, 4),
    cutoff=1.8,
    symmetry=True,
)
print(f"Lowest triplet exciton: {bse_triplet.energies[0]:.4f} eV "
      f"(binding {bse_triplet.binding[0]:.4f} eV)")

# 3. Macroscopic dielectric function: IPA vs. BSE
omegas = np.linspace(0.5, 6.0, 111)
eps_ipa = si.calc.get_dielectric_function(
    energies=omegas, damping=0.15, kernel="independent", bands=(4, 4), cutoff=1.8
)
eps_bse = si.calc.get_dielectric_function(
    energies=omegas, damping=0.15, kernel="bse", bands=(4, 4), cutoff=1.8
)

eps2_ipa = np.mean([np.trace(t).imag / 3.0 for t in eps_ipa.tensor])
eps2_bse = np.array([np.trace(t).imag / 3.0 for t in eps_bse.tensor])
eps2_ipa_arr = np.array([np.trace(t).imag / 3.0 for t in eps_ipa.tensor])

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(omegas, eps2_ipa_arr, ls="--", color="#888888", lw=1.4, label="IPA (PBE)")
ax.plot(omegas, eps2_bse, color="#d62728", lw=1.8, label="BSE (TDA)")
ax.set_xlabel("Photon Energy (eV)")
ax.set_ylabel(r"$\varepsilon_2(\omega)$")
ax.set_title("Bulk Si: IPA vs. BSE Optical Absorption")
ax.legend()
plt.tight_layout()
out_png = os.path.join(DATA, "si_bse_absorption.png")
plt.savefig(out_png, dpi=150)
print(f"Saved BSE absorption spectrum to {out_png}")
