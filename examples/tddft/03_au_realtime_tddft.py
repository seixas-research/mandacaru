"""Bulk fcc Gold (Au): Metallic Real-Time TD-DFT (RT-TD-DFT) propagation.

Propagates the Kohn-Sham states of metallic fcc Au in the velocity gauge
following an impulsive vector-potential kick along x, using fractional
Fermi-Dirac occupations and the adiabatic PBE kernel.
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
    basis={"name": "PAW-LCAO", "size": "DZP"},
    kpts={"size": (4, 4, 4), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.1},
)
au.get_potential_energy()

rt = au.calc.get_real_time(
    duration=0.4,
    time_step=0.005,
    direction="x",
    strength=1e-3,
    kernel="adiabatic",
    gauge="velocity",
)
print(f"fcc Au RT-TD-DFT: steps={len(rt.times)}, peak |J_x|={np.max(np.abs(rt.along)):.3e}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(rt.times, rt.along, color="#b8860b", lw=1.6)
ax.set_xlabel("Time (fs)")
ax.set_ylabel(r"Current density $J_x(t)$ ($e / (\mathrm{\AA}^2\,\mathrm{fs})$)")
ax.set_title("fcc Au: Metallic RT-TD-DFT Current Response (Adiabatic PBE)")
plt.tight_layout()
out_png = os.path.join(DATA, "au_realtime_current.png")
plt.savefig(out_png, dpi=150)
plt.close(fig)
print(f"Saved Au RT-TD-DFT current plot to {out_png}")
