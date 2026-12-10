"""Bulk fcc Gold (Au): TD-DFT Drude intraband + interband dielectric function.

Computes the frequency-dependent dielectric function epsilon(omega) of metallic
fcc Au with Fermi-Dirac smearing, including both the intraband Drude term
(-omega_p^2 / (omega * (omega + i * gamma_D))) and interband 5d -> 6sp transitions,
using both the independent-particle and adiabatic (ALDA/PBE) kernels.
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
e_tot = au.get_potential_energy()
print(f"fcc Au PBE total energy: {e_tot:.6f} eV")

omegas = np.linspace(0.4, 12.0, 117)
eps_ipa = au.calc.get_dielectric_function(
    energies=omegas,
    damping=0.15,
    drude_damping=0.08,
    kernel="independent",
)
eps_alda = au.calc.get_dielectric_function(
    energies=omegas,
    damping=0.15,
    drude_damping=0.08,
    kernel="adiabatic",
    cutoff=2.0,
)

wp_ev = np.sqrt(np.trace(eps_alda.plasma_frequency) / 3.0)
print(f"fcc Au Drude plasma frequency omega_p = {wp_ev:.2f} eV")
print(
    f"At omega = {omegas[0]:.2f} eV: Re[eps] = {eps_alda.epsilon[0].real:.2f}, "
    f"Im[eps] = {eps_alda.epsilon[0].imag:.2f}"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.axhline(0.0, color="#aaaaaa", lw=0.8)
ax1.plot(omegas, eps_ipa.epsilon.real, ls="--", color="#666666", lw=1.3, label="IPA Re[eps]")
ax1.plot(omegas, eps_alda.epsilon.real, color="#1f77b4", lw=1.8, label="ALDA Re[eps]")
ax1.set_xlabel("Photon Energy (eV)")
ax1.set_ylabel(r"$\operatorname{Re}[\varepsilon(\omega)]$")
ax1.set_title("fcc Au: Real Dielectric Function")
ax1.legend()

ax2.plot(omegas, eps_ipa.epsilon.imag, ls="--", color="#666666", lw=1.3, label="IPA Im[eps]")
ax2.plot(omegas, eps_alda.epsilon.imag, color="#d62728", lw=1.8, label="ALDA Im[eps]")
ax2.set_xlabel("Photon Energy (eV)")
ax2.set_ylabel(r"$\operatorname{Im}[\varepsilon(\omega)]$")
ax2.set_title("fcc Au: Imaginary Dielectric Function")
ax2.legend()

plt.tight_layout()
out_png = os.path.join(DATA, "au_drude_dielectric.png")
plt.savefig(out_png, dpi=150)
print(f"Saved Au dielectric spectrum to {out_png}")
