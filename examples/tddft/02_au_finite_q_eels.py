"""Bulk fcc Gold (Au): Finite-q TD-DFT EELS loss spectrum.

Computes the momentum-resolved macroscopic dielectric function and Electron
Energy-Loss Spectroscopy (EELS) loss function -Im[eps^-1_00(q, omega)] for
fcc Au at q = (0.25, 0, 0) using RPA (kernel='hartree') and ALDA (kernel='adiabatic')
with crystal local fields and little-group k-mesh symmetry reduction.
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

au = bulk("Au", "fcc", a=4.08)
au.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (4, 4, 4), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.1},
)
au.get_potential_energy()

omegas = np.linspace(2.0, 28.0, 53)
eels_rpa = au.calc.get_eels_spectrum(
    q_fractional=(0.25, 0.0, 0.0),
    energies=omegas,
    damping=0.6,
    cutoff=2.0,
    kernel="hartree",
    local_fields=True,
    use_symmetry=True,
)
eels_alda = au.calc.get_eels_spectrum(
    q_fractional=(0.25, 0.0, 0.0),
    energies=omegas,
    damping=0.6,
    cutoff=2.0,
    kernel="adiabatic",
    local_fields=True,
    use_symmetry=True,
)

print(
    f"fcc Au EELS q=(0.25, 0, 0) |q|={eels_rpa.q_norm:.3f} Bohr^-1 "
    f"(G={eels_rpa.g_vectors}, IBZ k={eels_rpa.ibz_k_points}/64)"
)
print(
    f"  RPA  peak: {eels_rpa.plasmon_peak_energy:.2f} eV "
    f"(loss={eels_rpa.plasmon_peak_loss:.3f})"
)
print(
    f"  ALDA peak: {eels_alda.plasmon_peak_energy:.2f} eV "
    f"(loss={eels_alda.plasmon_peak_loss:.3f})"
)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(omegas, eels_rpa.loss_function, ls="--", color="#1f77b4", lw=1.6, label="RPA (Hartree)")
ax.plot(omegas, eels_alda.loss_function, color="#d62728", lw=1.8, label="ALDA (PBE)")
ax.set_xlabel("Energy Loss (eV)")
ax.set_ylabel(r"$-\operatorname{Im}[\varepsilon^{-1}_{00}(\mathbf{q}, \omega)]$")
ax.set_title(r"fcc Au: Finite-$\mathbf{q}$ EELS Loss Spectrum ($\mathbf{q}=(0.25,0,0)$)")
ax.legend()
plt.tight_layout()
out_png = os.path.join(DATA, "au_finite_q_eels.png")
plt.savefig(out_png, dpi=150)
print(f"Saved Au EELS spectrum to {out_png}")
