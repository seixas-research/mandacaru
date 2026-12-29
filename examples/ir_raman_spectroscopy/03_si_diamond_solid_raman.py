"""Diamond Silicon (Si) solid: First-order Raman spectrum and IR silence.

Diamond Si (space group Fd-3m, centrosymmetric non-polar semiconductor) exhibits
vanishing Born effective charges (Z* = 0), making its triply degenerate T2g
optical phonon IR-inactive but strongly first-order Raman-active.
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

si = bulk("Si", "diamond", a=5.431)
calc = Mandacaru(
    method="dft",
    xc="pbe",
    # The minimal basis, the lightest grid and a coarse k mesh keep the run to a few minutes. The
    # selection rules hold (IR silent, Raman-active triplet), but neither the frequency nor the
    # activity is converged: use a larger basis, grid and k mesh for numbers to quote.
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
    kpts={"size": (2, 2, 2), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.0},
    txt=os.path.join(DATA, "si_raman.txt"),
)
si.calc = calc
si.get_potential_energy()

spec = calc.get_ir_raman_spectrum(
    displacement=0.01,
    compute_raman=True,
    nac=False,
    kpts=(2, 2, 2),
)

max_z = float(np.max(np.abs(spec.born_charges)))
print(f"Diamond Si: max |Z*| = {max_z:.3e} e (vanishes by inversion symmetry)")
print("Gamma-point optical modes (T2g triplet):")
for idx in range(3, 6):
    ir = spec.ir[idx]
    ram = spec.raman[idx]
    print(
        f"  mode {idx}: freq = {ir['frequency_cm1']:8.2f} cm^-1 | "
        f"IR = {ir['intensity_km_mol']:8.4f} km/mol | "
        f"Raman = {ram['activity_ang4_amu']:10.2f} A^4/amu | "
        f"depol = {ram['depolarization_natural']:.3f}"
    )

grid = np.linspace(0.0, 900.0, 900)
ram_curve = spec.raman_spectrum(grid, width_cm1=10.0, broadening="lorentzian")

csv_path = os.path.join(DATA, "si_raman_spectrum.csv")
np.savetxt(
    csv_path,
    np.column_stack([grid, ram_curve]),
    delimiter=",",
    header="frequency_cm1,raman_spectrum_ang4_amu_cm",
    comments="",
)

fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(grid, ram_curve, color="#1f618d", lw=1.7)
ax.set_xlabel(r"Raman shift ($\mathrm{cm}^{-1}$)")
ax.set_ylabel("Raman activity (arb. units)")
ax.set_title("Diamond Silicon First-Order Raman Spectrum (NAO-AE PBE/SZ)")
ax.grid(alpha=0.25)
fig.tight_layout()

fig_path = os.path.join(DATA, "si_raman_spectrum.png")
fig.savefig(fig_path, dpi=200)
plt.close(fig)
calc.close()
print(f"\nSaved spectrum CSV to {csv_path}")
print(f"Saved figure to {fig_path}")
