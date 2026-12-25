"""All-electron NAO-AE G0W0 quasiparticle band gap and BSE excitons on diamond Silicon.

Runs periodic NAO-AE PBE DFT on bulk Si, computes one-shot G0W0 quasiparticle corrections
with Godby-Needs plasmon-pole screening, and solves the Bethe-Salpeter Equation (TDA BSE)
to compare independent-particle (IPA) vs excitonic optical absorption.
"""

from __future__ import annotations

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
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
    kpts={"size": (2, 2, 2), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.0},
    txt=os.path.join(DATA, "si_nao_ae_gw_bse.txt"),
)
si.get_potential_energy()

# 1. One-shot G0W0 quasiparticle energies
gw = si.calc.get_gw(cutoff=1.8, bands=(4, 4), symmetry=True)
print(f"NAO-AE Si G0W0: KS direct gap = {gw.ks_direct_gap:.3f} eV -> QP direct gap = {gw.qp_direct_gap:.3f} eV")

# 2. Bethe-Salpeter Equation (BSE) excitons and optical absorption
bse = si.calc.get_excitations(num_states=4, approximation="tda", spin="singlet", kernel="bse", bands=(4, 4), cutoff=1.8)
print(f"Lowest BSE singlet exciton: {bse.energies[0]:.4f} eV (binding {bse.binding[0]:.4f} eV)")

omegas = np.linspace(0.5, 6.5, 121)
eps_ipa = si.calc.get_dielectric_function(energies=omegas, damping=0.15, kernel="independent", bands=(4, 4))
eps_bse = si.calc.get_dielectric_function(energies=omegas, damping=0.15, kernel="bse", bands=(4, 4), cutoff=1.8)

fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.plot(omegas, np.imag(eps_ipa.epsilon), "--", color="#7f8c8d", lw=1.4, label="IPA (NAO-AE PBE)")
ax.plot(omegas, np.imag(eps_bse.epsilon), color="#c0392b", lw=1.8, label="BSE (NAO-AE TDA)")
ax.set_xlabel("Photon Energy (eV)")
ax.set_ylabel(r"$\varepsilon_2(\omega)$")
ax.set_title("Bulk Si Optical Absorption: NAO-AE IPA vs BSE")
ax.legend(frameon=False)
fig.tight_layout()
out_png = os.path.join(DATA, "si_nao_ae_bse_absorption.png")
fig.savefig(out_png, dpi=150)
plt.close(fig)
si.calc.close()
print(f"Saved figure to {out_png}")
