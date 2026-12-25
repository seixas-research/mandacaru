"""Nonlinear optics (NLO) with all-electron NAO-AE DFT: hyperpolarizability and SHG.

1. Isolated CO molecule: finite-field static polarizability alpha, first hyperpolarizability
   beta, and diagonal second hyperpolarizability gamma.
2. Periodic crystals: Second-Harmonic Generation chi^(2)(-2w; w, w) comparing
   non-centrosymmetric zincblende BN (nonzero chi^(2)_xyz) against centrosymmetric
   diamond Silicon (chi^(2) = 0 by inversion symmetry).
"""

from __future__ import annotations

import os
import numpy as np
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# 1. Molecular static polarizability & hyperpolarizabilities (CO)
co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]])
co.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0},
    scf_options={"guesses": 1},
    txt=os.path.join(DATA, "co_hyperpolarizability.txt"),
)
co.get_potential_energy()
hyp = co.calc.get_hyperpolarizability(field_step=0.005, compute_gamma=True)
print("1. CO molecular static NLO (NAO-AE PBE/DZP):")
print(f"   alpha_iso = {hyp.alpha_iso_au:.4f} a.u.")
print(f"   beta_tot  = {hyp.beta_tot_au:.4f} a.u. ({hyp.beta_tot_esu_e30:.4f} x 10^-30 esu)")
print(f"   gamma_zzzz = {hyp.gamma_diagonal_au[2, 2]:.2f} a.u.\n")
co.calc.close()

# 2. Periodic crystal SHG: non-centrosymmetric zincblende BN vs centrosymmetric Si
omegas = np.linspace(0.0, 6.0, 61)
for name, atoms in (("Zincblende BN", bulk("BN", "zincblende", a=3.615)),
                    ("Diamond Si", bulk("Si", "diamond", a=5.43))):
    atoms.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        kpts={"size": (4, 4, 4), "gamma": True},
        smearing={"method": "fermi-dirac", "width": 0.0},
        txt=os.path.join(DATA, f"{name.lower().replace(' ', '_')}_shg.txt"),
    )
    atoms.get_potential_energy()
    shg = atoms.calc.get_shg(energies=omegas, damping=0.15)
    chi_xyz = np.asarray(shg.tensor_pm_per_v)[:, 0, 1, 2]
    print(f"2. {name}: |chi^(2)_xyz(0)| = {abs(chi_xyz[0]):.4f} pm/V, max |chi^(2)_xyz| = {np.max(np.abs(chi_xyz)):.4f} pm/V")
    atoms.calc.close()
