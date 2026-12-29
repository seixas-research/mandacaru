"""Zincblende BN solid: IR and Raman spectroscopy with Non-Analytical Correction (NAC).

Zincblende BN (space group F-43m, non-centrosymmetric polar crystal) has optical
Gamma-point phonons that are both IR-active and first-order Raman-active.
This example computes:
  1. Gamma-point harmonic dynamical matrix and eigenmodes,
  2. Modern-theory (Berry-phase) Born effective charges Z* and high-frequency
     dielectric tensor eps_inf,
  3. IR and Placzek Raman spectra WITHOUT and WITH Non-Analytical Correction
     (NAC) along q -> (0, 0, 1), resolving the longitudinal-optical (LO) and
     transverse-optical (TO) mode splitting in both IR and Raman spectra.
"""

from __future__ import annotations

import os
from ase.build import bulk
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

bn = bulk("BN", "zincblende", a=3.615)
calc = Mandacaru(
    method="dft",
    xc="pbe",
    # A coarse k mesh keeps the response within its 3 GB limit and the run in minutes; raise it
    # (and check the memory) to converge the frequencies.
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 1},
    kpts={"size": (2, 2, 2), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.0},
    txt=os.path.join(DATA, "bn_ir_raman_nac.txt"),
)
bn.calc = calc
bn.get_potential_energy()

# Compute Gamma-point phonons, Berry-phase Z*, eps_inf, and Placzek Raman tensors.
spec_to = calc.get_ir_raman_spectrum(
    displacement=0.01,
    compute_raman=True,
    nac=False,
    kpts=(2, 2, 2),
    dielectric_kernel="independent",
)
# Apply Non-Analytical Correction (NAC) along q -> [0, 0, 1] at zero extra SCF cost.
spec_nac = spec_to.with_nac(q_direction=(0.0, 0.0, 1.0))

z_b = spec_nac.born_charges[0, 0, 0]
z_n = spec_nac.born_charges[1, 0, 0]
eps_xx = spec_nac.dielectric_inf[0, 0]
print(f"Zincblende BN: Z*(B) = {z_b:+.4f} e, Z*(N) = {z_n:+.4f} e, eps_inf = {eps_xx:.3f}")
print(f"ASR residual:  {spec_nac.sum_rule['residual']:.3e} e")

print("\nOptical modes WITHOUT NAC (TO degenerate triplet):")
for idx in range(3, 6):
    ir = spec_to.ir[idx]
    ram = spec_to.raman[idx]
    print(
        f"  mode {idx}: freq = {ir['frequency_cm1']:8.2f} cm^-1 | "
        f"IR = {ir['intensity_km_mol']:8.2f} km/mol | "
        f"Raman = {ram['activity_ang4_amu']:8.2f} A^4/amu"
    )

print("\nOptical modes WITH NAC along q = (0, 0, 1) (2x TO + 1x LO):")
for idx in range(3, 6):
    ir = spec_nac.ir[idx]
    ram = spec_nac.raman[idx]
    label = "LO" if idx == 5 else "TO"
    print(
        f"  mode {idx} ({label}): freq = {ir['frequency_cm1']:8.2f} cm^-1 | "
        f"IR = {ir['intensity_km_mol']:8.2f} km/mol | "
        f"Raman = {ram['activity_ang4_amu']:8.2f} A^4/amu | "
        f"depol = {ram['depolarization_natural']:.3f}"
    )

grid = np.linspace(0.0, 1800.0, 1000)
ir_to = spec_to.ir_spectrum(grid, width_cm1=15.0, broadening="lorentzian")
ir_nac = spec_nac.ir_spectrum(grid, width_cm1=15.0, broadening="lorentzian")
ram_to = spec_to.raman_spectrum(grid, width_cm1=15.0, broadening="lorentzian")
ram_nac = spec_nac.raman_spectrum(grid, width_cm1=15.0, broadening="lorentzian")

csv_path = os.path.join(DATA, "bn_ir_raman_nac_spectrum.csv")
np.savetxt(
    csv_path,
    np.column_stack([grid, ir_to, ir_nac, ram_to, ram_nac]),
    delimiter=",",
    header="frequency_cm1,ir_no_nac,ir_with_nac,raman_no_nac,raman_with_nac",
    comments="",
)

fig, (ax_ir, ax_ram) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
ax_ir.plot(grid, ir_to, "--", color="#7f8c8d", lw=1.4, label="Without NAC (TO only)")
ax_ir.plot(grid, ir_nac, color="#1f4e79", lw=1.7, label="With NAC, q=(0,0,1) (TO + LO)")
ax_ir.set_ylabel("IR intensity (arb. units)")
ax_ir.set_title("Zincblende BN: IR and Raman Spectra with LO-TO Splitting (NAC)")
ax_ir.legend(frameon=False)
ax_ir.grid(alpha=0.25)

ax_ram.plot(grid, ram_to, "--", color="#7f8c8d", lw=1.4, label="Without NAC (TO only)")
ax_ram.plot(grid, ram_nac, color="#b03a2e", lw=1.7, label="With NAC, q=(0,0,1) (TO + LO)")
ax_ram.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
ax_ram.set_ylabel("Raman activity (arb. units)")
ax_ram.legend(frameon=False)
ax_ram.grid(alpha=0.25)

fig.tight_layout()
fig_path = os.path.join(DATA, "bn_ir_raman_nac_spectrum.png")
fig.savefig(fig_path, dpi=200)
plt.close(fig)
calc.close()
print(f"\nSaved spectrum CSV to {csv_path}")
print(f"Saved figure to {fig_path}")
