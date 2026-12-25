"""Water (H2O) molecule: IR and Raman spectroscopy with NAO-AE DFT.

Computes harmonic vibrational frequencies, Born effective charges (with Acoustic
Sum Rule check), infrared (IR) intensities, and Placzek Raman activities and
depolarization ratios for an isolated H2O molecule using all-electron NAO-AE DFT.
Exports broadened spectra to CSV and plots IR and Raman spectra side by side.
"""

from __future__ import annotations

import os
from ase import Atoms
from ase.optimize import BFGS
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

h2o = Atoms(
    symbols=["O", "H", "H"],
    positions=[
        [0.0, 0.0, 0.0],
        [0.0, 0.757, 0.586],
        [0.0, -0.757, 0.586],
    ],
)
h2o.center(vacuum=4.0)

calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 1},
    txt=os.path.join(DATA, "h2o_ir_raman.txt"),
)
h2o.calc = calc

# Relax geometry before harmonic vibrational analysis so forces vanish.
BFGS(h2o, logfile=None).run(fmax=0.01)

spec = calc.get_ir_raman_spectrum(
    displacement=0.01,
    field_step=0.002,
    compute_raman=True,
    impose_asr=True,
)

print("H2O harmonic modes (NAO-AE PBE/DZP):")
print(f"  Born charge ASR residual: {spec.sum_rule['residual']:.3e} e")
print(
    f"{'mode':>4s}  {'freq (cm^-1)':>12s}  {'IR (km/mol)':>12s}  "
    f"{'Raman (A^4/amu)':>16s}  {'depol (nat)':>12s}"
)
for idx, ir in enumerate(spec.ir):
    ram = spec.raman[idx] if spec.raman is not None else None
    act = ram["activity_ang4_amu"] if ram is not None else 0.0
    dep = ram["depolarization_natural"] if ram is not None else 0.0
    print(
        f"{ir['mode']:4d}  {ir['frequency_cm1']:12.2f}  "
        f"{ir['intensity_km_mol']:12.3f}  {act:16.3f}  {dep:12.4f}"
    )

grid = np.linspace(0.0, 4200.0, 1200)
ir_curve = spec.ir_spectrum(grid, width_cm1=20.0, broadening="lorentzian")
ram_curve = spec.raman_spectrum(grid, width_cm1=20.0, broadening="lorentzian")

csv_path = os.path.join(DATA, "h2o_ir_raman_spectrum.csv")
np.savetxt(
    csv_path,
    np.column_stack([grid, ir_curve, ram_curve]),
    delimiter=",",
    header="frequency_cm1,ir_spectrum_km_mol_cm,raman_spectrum_ang4_amu_cm",
    comments="",
)

fig, (ax_ir, ax_ram) = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True)
ax_ir.plot(grid, ir_curve, color="#1f4e79", lw=1.6)
ax_ir.set_ylabel("IR intensity (arb. units)")
ax_ir.set_title("H2O Molecular IR and Raman Spectra (NAO-AE PBE/DZP)")
ax_ir.grid(alpha=0.25)

ax_ram.plot(grid, ram_curve, color="#b03a2e", lw=1.6)
ax_ram.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
ax_ram.set_ylabel("Raman activity (arb. units)")
ax_ram.grid(alpha=0.25)

fig.tight_layout()
fig_path = os.path.join(DATA, "h2o_ir_raman_spectrum.png")
fig.savefig(fig_path, dpi=200)
plt.close(fig)
calc.close()
print(f"\nSaved spectrum CSV to {csv_path}")
print(f"Saved figure to {fig_path}")
