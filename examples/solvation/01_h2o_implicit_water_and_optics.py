"""H2O molecule in implicit SCCS water: hydration energy and optical solvation modes.

Generates ground-state PAW-LCAO datasets for O and H, runs PBE DFT in vacuum and
in implicit water (SCCS continuum dielectric + cavitation), prints the solvation
energy breakdown, and compares optical dielectric spectra across vacuum,
``gs_only``, and ``nonequilibrium`` (epsilon_inf local-field) modes.
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru, _native

HA_TO_KCAL_MOL = 627.5094740631
HA_TO_EV = 27.211386245988

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PAW_DIR = os.path.join(DATA, "paw_gs")
os.makedirs(PAW_DIR, exist_ok=True)

for sym in ("O", "H"):
    _native.Session.generate_core_hole_paw(
        sym,
        functional="pbe",
        relativity="scalar",
        core_hole="gs",
        output_path=os.path.join(PAW_DIR, f"{sym}.json"),
    )

# H2O geometry inside a 12 Bohr (~6.35 A) cubic box
L = 6.350126
r_oh = 0.96
half_angle = np.radians(104.5 * 0.5)
dx = r_oh * np.sin(half_angle)
dz = r_oh * np.cos(half_angle)

def make_water_atoms():
    return Atoms(
        "OH2",
        positions=[
            [0.5 * L, 0.5 * L, 0.5 * L],
            [0.5 * L + dx, 0.5 * L, 0.5 * L + dz],
            [0.5 * L - dx, 0.5 * L, 0.5 * L + dz],
        ],
        cell=[L, L, L],
        pbc=True,
    )

common = dict(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "DZP", "paw_dataset": PAW_DIR},
    kpts={"size": (1, 1, 1), "gamma": True},
    grid_spacing=0.32,
    symmetry=False,
)

# 1. Vacuum reference
h2o_vac = make_water_atoms()
h2o_vac.calc = Mandacaru(**common)
e_vac_ev = h2o_vac.get_potential_energy()

# 2. Implicit SCCS water
h2o_sol = make_water_atoms()
h2o_sol.calc = Mandacaru(**common, solvent="water")
e_sol_ev = h2o_sol.get_potential_energy()

res_sol = h2o_sol.calc.result.periodic
delta_g_ev = e_sol_ev - e_vac_ev
delta_g_kcal = delta_g_ev * (HA_TO_KCAL_MOL / HA_TO_EV)
print(res_sol.solvation_txt)
print(f"Hydration energy DeltaG_solv = {delta_g_kcal:.3f} kcal/mol ({delta_g_ev:.4f} eV)")
assert delta_g_kcal < -1.0

# 3. Optical dielectric function: vacuum vs water (gs_only) vs water (nonequilibrium)
energies_ev = np.linspace(0.5, 16.0, 120).tolist()
eps_vac = _native.Session.crystal_dielectric_function(
    h2o_vac.calc.result.periodic, energies=energies_ev, damping=0.35
)
eps_gs = _native.Session.crystal_dielectric_function(
    res_sol, energies=energies_ev, damping=0.35, solvent_optical_mode="gs_only"
)
eps_noneq = _native.Session.crystal_dielectric_function(
    res_sol, energies=energies_ev, damping=0.35, solvent_optical_mode="nonequilibrium"
)

def iso_static(d):
    t = np.asarray(d["static_tensor"]).reshape(3, 3)
    return float(np.trace(t) / 3.0)

print(
    f"Static eps_iso: vac={iso_static(eps_vac):.5f}, "
    f"water(gs_only)={iso_static(eps_gs):.5f}, "
    f"water(noneq)={iso_static(eps_noneq):.5f}"
)
assert iso_static(eps_noneq) > iso_static(eps_gs)

e_grid = np.asarray(eps_vac["energies"])
im_vac = np.imag(eps_vac["epsilon"])
im_gs = np.imag(eps_gs["epsilon"])
im_noneq = np.imag(eps_noneq["epsilon"])

np.savetxt(
    os.path.join(DATA, "h2o_solvation_optics.csv"),
    np.column_stack([e_grid, im_vac, im_gs, im_noneq]),
    delimiter=",",
    header="energy_ev,im_eps_vac,im_eps_water_gs_only,im_eps_water_noneq",
    comments="",
)

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(e_grid, im_vac, color="k", lw=1.5, ls=":", label="Vacuum")
ax.plot(e_grid, im_gs, color="#1f77b4", lw=1.6, label="Water (gs_only)")
ax.plot(e_grid, im_noneq, color="#d62728", lw=1.8, label="Water (nonequilibrium)")
ax.set_xlabel("Photon Energy (eV)")
ax.set_ylabel(r"$\mathrm{Im}[\varepsilon(\omega)]$")
ax.set_title(r"$\mathrm{H_2O}$ Optical Absorption in Implicit Water (SCCS)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(DATA, "h2o_solvation_optics.png"), dpi=150)
plt.close(fig)
