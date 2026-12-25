"""AB-Stacked (Bernal) Bilayer Graphene: External Electric Field Band Gap Opening & Charge Transfer.

Applies a perpendicular sawtooth electric field E_z (0.0, 0.2, 0.5, 1.0 V/A) with
Bengtsson planar dipole correction to AB-stacked bilayer graphene, tracks the
field-induced band gap opening near the Dirac K-point, and quantifies interlayer
charge transfer using Hirshfeld partial charge analysis.
"""

import math
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

a = 2.46
c_vac = 14.0
d_inter = 3.35
z_bot = 0.5 - 0.5 * (d_inter / c_vac)
z_top = 0.5 + 0.5 * (d_inter / c_vac)

bilayer = Atoms(
    symbols=["C", "C", "C", "C"],
    cell=[[a, 0.0, 0.0], [0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c_vac]],
    scaled_positions=[
        [0.0, 0.0, z_bot],
        [1.0 / 3.0, 1.0 / 3.0, z_bot],
        [1.0 / 3.0, 1.0 / 3.0, z_top],
        [2.0 / 3.0, 2.0 / 3.0, z_top],
    ],
    pbc=[True, True, True],
)

# Fine path across the Dirac K-point (1/3, -1/3, 0) for a 60-degree hexagonal cell
k_line = np.array([[1.0 / 3.0 + i * 0.004, -1.0 / 3.0 + i * 0.002, 0.0] for i in range(-10, 11)])
fields = [0.0, 0.2, 0.5, 1.0]
gaps_ev = []
interlayer_dq = []
band_snapshots = {}

for ez in fields:
    atoms = bilayer.copy()
    txt_file = os.path.join(DATA, f"bilayer_ez_{ez:.1f}.txt")
    atoms.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "PAW-LCAO", "size": "SZ"},
        kpts={"size": (6, 6, 1), "gamma": True},
        smearing={"method": "fermi-dirac", "width": 0.02},
        electric_field=[0.0, 0.0, ez] if ez > 0.0 else None,
        dipole_correction=ez > 0.0,
        sawtooth_center=[0.5, 0.5, 0.5],
        charge_analysis=["hirshfeld"],
        txt=txt_file,
    )
    atoms.get_potential_energy()
    bs = atoms.calc.band_structure(path=k_line.tolist(), npoints=len(k_line))
    e_rel = bs.energies[0] - bs.reference
    min_gap = float(np.min(e_rel[:, 8] - e_rel[:, 7]))
    pc = atoms.calc.results["partial_charges"]["hirshfeld"]
    dq = abs((pc["charges"][2] + pc["charges"][3]) - (pc["charges"][0] + pc["charges"][1]))
    gaps_ev.append(min_gap)
    interlayer_dq.append(dq)
    if ez in (0.0, 1.0):
        band_snapshots[ez] = e_rel
    print(f"Ez = {ez:.2f} V/A: min_gap = {min_gap:.4f} eV, |q_top - q_bot| = {dq:.5f} e")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
dk = np.linspace(-0.04, 0.04, len(k_line))
for b in range(6, 10):
    ax1.plot(dk, band_snapshots[0.0][:, b], ls="--", color="#888888", lw=1.2,
             label="Ez = 0.0 V/A" if b == 7 else None)
    ax1.plot(dk, band_snapshots[1.0][:, b], color="#d62728", lw=1.7,
             label="Ez = 1.0 V/A" if b == 7 else None)
ax1.axhline(0.0, color="#444444", lw=0.7, ls=":")
ax1.set_xlabel(r"$\Delta k$ around $K$")
ax1.set_ylabel(r"$E - E_F$ (eV)")
ax1.set_title("AB Bilayer Graphene: Band Gap Opening near K")
ax1.set_ylim(-1.2, 1.2)
ax1.legend()

ax2.plot(fields, gaps_ev, "o-", color="#1f77b4", lw=1.8, label="Band gap (eV)")
ax2_r = ax2.twinx()
ax2_r.plot(fields, interlayer_dq, "s--", color="#2ca02c", lw=1.5, label=r"$|\Delta q|$ (e)")
ax2.set_xlabel(r"External Field $E_z$ (V/$\AA$)")
ax2.set_ylabel("Band Gap (eV)", color="#1f77b4")
ax2_r.set_ylabel(r"Interlayer Charge Transfer $|q_{\mathrm{top}} - q_{\mathrm{bot}}|$ (e)", color="#2ca02c")
ax2.set_title("Field-Induced Gap & Charge Transfer")

plt.tight_layout()
out_png = os.path.join(DATA, "bilayer_graphene_efield.png")
plt.savefig(out_png, dpi=150)
plt.close(fig)
print(f"Saved bilayer graphene E-field figure to {out_png}")
