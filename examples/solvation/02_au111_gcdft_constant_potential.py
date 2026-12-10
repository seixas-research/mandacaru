"""Constant-potential GC-DFT on an Au(111) slab in 1.0 M aqueous electrolyte.

Builds a 2-layer Au(111) 1x1 slab in 1.0 M linearized Poisson-Boltzmann
aqueous electrolyte, determines the neutral Potential of Zero Charge (U_PZC),
and sweeps electrode potential across U_PZC - 0.5 V, U_PZC, and U_PZC + 0.5 V
to evaluate excess surface charge q(U), Grand Potential Omega(U), and
differential capacitance C_d.
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

PAW_V3 = "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3"
paw_opt = PAW_V3 if os.path.isdir(PAW_V3) else os.environ.get("MANDACARU_PAW_PATH")
if paw_opt is not None:
    os.environ["MANDACARU_PAW_PATH"] = paw_opt
basis = {"name": "PAW-LCAO", "size": "SZ"}
paw_dir = None
if paw_opt is not None:
    pbe_sr = os.path.join(paw_opt, "pbe-sr")
    paw_dir = pbe_sr if os.path.isdir(pbe_sr) else paw_opt
    basis["paw_dataset"] = paw_dir

# 2-layer Au(111) 1x1 slab in 18 Bohr (~9.525 A) c-axis with aqueous electrolyte gap
a = 2.88
c = 9.525
d_z = 2.35
cell = [
    [a, 0.0, 0.0],
    [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
    [0.0, 0.0, c],
]
slab = Atoms(
    "Au2",
    scaled_positions=[
        [0.0, 0.0, 0.5 - 0.5 * d_z / c],
        [1.0 / 3.0, 1.0 / 3.0, 0.5 + 0.5 * d_z / c],
    ],
    cell=cell,
    pbc=True,
)
slab.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis=basis,
    paw_dataset=paw_dir,
    kpts={"size": (3, 3, 1), "gamma": True},
    grid_spacing=0.35,
    smearing={"method": "fermi-dirac", "width": 0.1},
    symmetry=False,
    solvent="water",
    electrolyte_conc=1.0,
    pb_mode="linear",
)

# 1. Neutral reference -> U_PZC
slab.get_potential_energy()
neutral_res = slab.calc.result.periodic
print(neutral_res.solvation_txt)

problem = slab.calc.periodic_problem
wf0_ev = -slab.calc.get_fermi_level()
pzc_she_v = wf0_ev - 4.44
print(f"Neutral WF = {wf0_ev:.3f} eV, U_PZC = {pzc_she_v:.3f} V vs. SHE")

# 2. Constant-potential GC-DFT sweep
potentials = [pzc_she_v - 0.5, pzc_she_v, pzc_she_v + 0.5]
rows = []
for u in potentials:
    gc = problem.solve_constant_potential(
        target_potential=float(u),
        potential_ref="SHE",
        she_reference=4.44,
        potential_tol=0.02,
        max_outer_steps=12,
    )
    print(gc["electrochemistry_txt"])
    q_ion = gc["result"].diffuse_ionic_charge
    net = gc["excess_charge_e"] + q_ion
    assert gc["converged"], f"GC-DFT did not converge at U={u:.3f} V"
    assert abs(net) < 1e-4, f"Charge neutrality violated: {net}"
    rows.append((
        u,
        gc["potential_she_v"],
        gc["converged_electrons"],
        gc["excess_charge_e"],
        gc["surface_charge_uc_cm2"],
        q_ion,
        gc["grand_potential_ev"],
    ))

arr = np.array(rows)
u_vals = arr[:, 1]
sigma_vals = arr[:, 4]
omega_vals = arr[:, 6]
cd_vals = np.gradient(sigma_vals, u_vals)
print(f"Differential capacitance C_d = {cd_vals[1]:.2f} uF/cm^2 at U_PZC")
assert omega_vals[0] + omega_vals[2] - 2.0 * omega_vals[1] < 0.0

np.savetxt(
    os.path.join(DATA, "au111_gcdft_sweep.csv"),
    np.column_stack([arr, cd_vals]),
    delimiter=",",
    header="u_target_she_v,u_conv_she_v,electrons,excess_charge_e,sigma_uc_cm2,diffuse_q_ion_e,grand_potential_ev,c_diff_uf_cm2",
    comments="",
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
ax1.plot(u_vals - pzc_she_v, sigma_vals, "o-", color="#1f77b4", lw=1.8)
ax1.axhline(0.0, color="gray", lw=0.8, ls="--")
ax1.set_xlabel(r"$U - U_{\mathrm{PZC}}$ (V)")
ax1.set_ylabel(r"Surface Charge $\sigma$ ($\mu\mathrm{C/cm^2}$)")
ax1.set_title("Au(111) EDL Charging Curve (1.0 M LPB)")

ax2.plot(u_vals - pzc_she_v, omega_vals - omega_vals[1], "s-", color="#d62728", lw=1.8)
ax2.set_xlabel(r"$U - U_{\mathrm{PZC}}$ (V)")
ax2.set_ylabel(r"$\Omega(U) - \Omega(U_{\mathrm{PZC}})$ (eV)")
ax2.set_title("Grand Potential Parabola")

plt.tight_layout()
plt.savefig(os.path.join(DATA, "au111_gcdft_sweep.png"), dpi=150)
plt.close(fig)
