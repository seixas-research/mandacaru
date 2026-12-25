"""All-electron NAO-AE implicit continuum solvation (molecular and periodic with electrolyte).

Uses the cusp-free Reaction-Field SCCS-GPE solver with cubic B-spline interpolation:
1. Isolated H2O in vacuum vs implicit water (no periodic box or PAW files needed): reports
   hydration free energy and solvated analytic forces.
2. Periodic H2O in 0.5 M nonlinear Poisson-Boltzmann (NLPB) aqueous electrolyte.
"""

from __future__ import annotations

import os
import numpy as np
from ase import Atoms
from ase.units import kcal, mol

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# 1. Isolated molecular H2O (no periodic boundary conditions)
h2o = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])
mol_basis = {"name": "NAO-AE", "size": "DZP", "integration_level": 0}

h2o.calc = Mandacaru(method="dft", xc="pbe", basis=mol_basis, scf_options={"guesses": 1})
e_vac = h2o.get_potential_energy()
h2o.calc.close()

h2o.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis=mol_basis,
    scf_options={"guesses": 1},
    solvent="water",
    txt=os.path.join(DATA, "h2o_nao_ae_molecular_water.txt"),
)
e_solv = h2o.get_potential_energy()
forces = h2o.get_forces()
dg_kcal = (e_solv - e_vac) / (kcal / mol)
print(f"1. Molecular NAO-AE H2O hydration energy: {dg_kcal:.2f} kcal/mol ({e_solv - e_vac:.4f} eV)")
print(f"   Solvated max |F|: {np.max(np.abs(forces)):.4f} eV/A")
print(h2o.calc.result.solvation.txt)
h2o.calc.close()

# 2. Periodic NAO-AE H2O in 0.5 M nonlinear Poisson-Boltzmann (NLPB) aqueous electrolyte
cell = Atoms(
    "OH2",
    positions=[[2.65, 2.65, 2.65], [2.65, 3.407, 3.236], [2.65, 1.893, 3.236]],
    cell=[5.3, 5.3, 5.3],
    pbc=True,
)
cell.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
    kpts={"size": (1, 1, 1), "gamma": True},
    solvent="water",
    electrolyte_conc=0.5,
    pb_mode="nonlinear",
    txt=os.path.join(DATA, "h2o_nao_ae_periodic_nlpb.txt"),
)
e_el = cell.get_potential_energy()
print(f"\n2. Periodic NAO-AE H2O in 0.5 M NLPB electrolyte: E = {e_el:.4f} eV")
print(cell.calc.result.solvation.txt)
cell.calc.close()
