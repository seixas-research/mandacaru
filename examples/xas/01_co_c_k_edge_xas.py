"""CO molecule: C K-edge XAS / XANES with half-core-hole (hch1s) TP-DFT.

Generates a half-core-hole (hch1s) PAW-LCAO dataset for the absorbing Carbon
atom and a ground-state (gs) dataset for Oxygen, runs PBE SCF on CO oriented
along the z-axis in a periodic box, computes the polarization-resolved PAW XAS
spectrum with GPAW-style energy-dependent broadening, and saves CSV + PNG
outputs to ``examples/xas/data/``.
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru, _native

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PAW_DIR = os.path.join(DATA, "paw_hch1s")
os.makedirs(PAW_DIR, exist_ok=True)

# 1. Generate hch1s PAW dataset for Carbon and ground-state dataset for Oxygen
_native.Session.generate_core_hole_paw(
    "C",
    functional="pbe",
    relativity="scalar",
    core_hole="hch1s",
    output_path=os.path.join(PAW_DIR, "C.json"),
)
_native.Session.generate_core_hole_paw(
    "O",
    functional="pbe",
    relativity="scalar",
    core_hole="gs",
    output_path=os.path.join(PAW_DIR, "O.json"),
)

# 2. CO molecule aligned along z inside a 12 Bohr (~6.35 A) cubic box
L = 6.35
d_co = 1.128
co = Atoms(
    "CO",
    positions=[[0.5 * L, 0.5 * L, 0.5 * L - 0.5 * d_co], [0.5 * L, 0.5 * L, 0.5 * L + 0.5 * d_co]],
    cell=[L, L, L],
    pbc=True,
)
co.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "DZP", "paw_dataset": PAW_DIR},
    kpts={"size": (1, 1, 1), "gamma": True},
)
co.get_potential_energy()

# 3. Evaluate C K-edge XAS spectrum (aligned to ~287.4 eV CO C 1s -> 2pi* onset)
onset_ev = 287.4
energies_ev = np.linspace(onset_ev - 5.0, onset_ev + 25.0, 201).tolist()
xas = _native.Session.crystal_xas(
    co.calc.result.periodic,
    absorbing_atom=0,
    core_hole="hch1s",
    energies=energies_ev,
    broadening="gpaw_ramp",
    fwhm=0.5,
    fwhm_max=3.0,
    e_onset=onset_ev + 5.0,
    e_ramp_end=onset_ev + 15.0,
    dscf_onset=onset_ev,
)
print(xas["txt"])

with open(os.path.join(DATA, "co_c_k_edge_xas.csv"), "w", encoding="utf-8") as f:
    f.write(xas["csv"])

# 4. Plot polarization-resolved (x/y pi* vs. z sigma*) and isotropic XANES spectra
fig, ax = plt.subplots(figsize=(7, 4.5))
e = np.array(xas["energies"])
sigma_xy = 0.5 * (np.array(xas["sigma_x"]) + np.array(xas["sigma_y"]))
sigma_z = np.array(xas["sigma_z"])
sigma_iso = np.array(xas["sigma_iso"])

ax.plot(e, sigma_xy, color="#1f77b4", lw=1.6, label=r"$\sigma_{xy}$ ($\pi^*$)")
ax.plot(e, sigma_z, color="#d62728", lw=1.6, ls="--", label=r"$\sigma_z$ ($\sigma^*$)")
ax.plot(e, sigma_iso, color="k", lw=1.8, alpha=0.8, label=r"$\sigma_{\mathrm{iso}}$")
ax.set_xlabel("Photon Energy (eV)")
ax.set_ylabel("XAS Cross-Section (arb. units)")
ax.set_title("CO C K-Edge XANES (hch1s TP-DFT)")
ax.legend()
plt.tight_layout()
out_png = os.path.join(DATA, "co_c_k_edge_xas.png")
plt.savefig(out_png, dpi=150)
print(f"Saved CO C K-edge XAS plot to {out_png}")
