"""Silicon diamond crystal: G0W0 band structure and PAW-projected PDOS.

Computes G0W0 quasiparticle corrections on a 2x2x2 Gamma-centered mesh,
Fourier-interpolates Delta E^QP onto the Gamma -> X -> L -> Gamma high-symmetry
path, evaluates the VBM-aligned GW Total DOS and PDOS, and saves CSV/JSON data
plus a side-by-side PNG figure in ``examples/gw/data/``.
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.build import bulk
from mandacaru import Mandacaru, _native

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
periodic = si.calc.result.periodic

# 1. G0W0 quasiparticle eigenvalues
gw = _native.Session.crystal_g0w0(periodic, cutoff=1.8, bands=(4, 4), symmetry=True)

# 2. High-symmetry k-path: Gamma -> X -> L -> Gamma
waypoints = [
    [0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5],
    [0.5, 0.5, 0.5],
    [0.0, 0.0, 0.0],
]
k_path = []
steps = 12
for a, b in zip(waypoints[:-1], waypoints[1:]):
    for i in range(steps):
        t = i / steps
        k_path.append([a[j] * (1.0 - t) + b[j] * t for j in range(3)])
k_path.append(waypoints[-1])

gw_bands = _native.Session.crystal_gw_bands(periodic, gw["qp_eigenvalues"], k_path)
print(gw_bands["txt"])

with open(os.path.join(DATA, "si_gw_bands.csv"), "w", encoding="utf-8") as f:
    f.write(gw_bands["csv"])

# 3. GW Total DOS and PDOS (in Hartree internally, converted via atomic_units=False -> eV)
# Note: crystal_gw_dos shifts energies relative to VBM in CSV/JSON outputs.
energies_ev = np.linspace(gw_bands["vbm"] - 8.0, gw_bands["cbm"] + 8.0, 241).tolist()
gw_dos = _native.Session.crystal_gw_dos(periodic, gw["qp_eigenvalues"], energies_ev, width=0.15)
with open(os.path.join(DATA, "si_gw_dos.csv"), "w", encoding="utf-8") as f:
    f.write(gw_dos["csv"])

# 4. Plot KS vs G0W0 band structure and GW DOS
ks_ev = (np.array(gw_bands["ks_eigenvalues"])[0] - gw_bands["vbm"] / 27.211386245988) * 27.211386245988
qp_ev = (np.array(gw_bands["qp_eigenvalues"])[0] - gw_bands["vbm"] / 27.211386245988) * 27.211386245988
# Shift KS bands so KS VBM is aligned at 0 eV for visual gap comparison
ks_vbm = float(np.max(ks_ev[:, 3]))
ks_ev_shifted = ks_ev - ks_vbm
qp_vbm = float(np.max(qp_ev[:, 3]))
qp_ev_shifted = qp_ev - qp_vbm

fig, (ax_b, ax_d) = plt.subplots(
    1, 2, figsize=(10, 5), sharey=True, gridspec_kw={"width_ratios": [2.2, 1.0]}
)
x = np.arange(len(k_path))
for b in range(ks_ev.shape[1]):
    ax_b.plot(x, ks_ev_shifted[:, b], color="#888888", lw=1.0, ls="--", label="PBE" if b == 0 else None)
    ax_b.plot(x, qp_ev_shifted[:, b], color="#1f77b4", lw=1.6, label="G0W0" if b == 0 else None)
ax_b.axhline(0.0, color="k", lw=0.8, ls=":")
ax_b.set_xticks([0, steps, 2 * steps, 3 * steps])
ax_b.set_xticklabels([r"$\Gamma$", "X", "L", r"$\Gamma$"])
ax_b.set_ylabel("Energy - VBM (eV)")
ax_b.set_title("Bulk Si: PBE vs. G0W0 Bands")
ax_b.legend(loc="upper right")
ax_b.set_ylim(-8.0, 8.0)

e_rel = np.array(energies_ev) - gw_dos["vbm"]
tot_dos = np.array(gw_dos["total_dos"])
ax_d.plot(tot_dos, e_rel, color="#1f77b4", lw=1.5, label="Total DOS")
ax_d.axhline(0.0, color="k", lw=0.8, ls=":")
ax_d.set_xlabel("DOS (states / Ha)")
ax_d.set_title("G0W0 DOS")
ax_d.legend(loc="upper right")

plt.tight_layout()
out_png = os.path.join(DATA, "si_gw_bands_dos.png")
plt.savefig(out_png, dpi=150)
print(f"Saved GW band structure + DOS plot to {out_png}")
