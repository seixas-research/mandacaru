"""Crystal elastic constants (C_ij) in Voigt notation with NAO-AE DFT on diamond Silicon.

Computes the symmetry-reduced 6x6 elastic stiffness tensor C_ij (GPa), compliance tensor,
Voigt/Reuss/Hill bulk (B), shear (G), and Young's (E) moduli, Poisson's ratio (nu), and
Born mechanical stability criteria using analytical stress-strain deformations.
"""

from __future__ import annotations

import os
import numpy as np
from ase.build import bulk

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0},
    kpts={"size": (4, 4, 4), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.0},
    txt=os.path.join(DATA, "si_elastic_nao_ae.txt"),
)
si.get_potential_energy()

el = si.calc.get_elastic_constants(
    method="stress_strain",
    convention="lagrangian",
    strains=(0.005,),
    use_symmetry=True,
    relax_ions=False,
)

c = el.stiffness_gpa
m = el.moduli_gpa
print(f"Space group: {el.space_group_symbol} (#{el.space_group_number}, {el.crystal_system})")
print(f"Deformed runs: {el.deformed_runs} | Fit residual: {el.fit_residual_gpa:.3f} GPa")
print(f"C11 = {c[0, 0]:.2f} GPa | C12 = {c[0, 1]:.2f} GPa | C44 = {c[3, 3]:.2f} GPa")
print(
    f"Hill averages: B = {m['bulk_hill']:.2f} GPa, G = {m['shear_hill']:.2f} GPa, "
    f"E = {m['young_hill']:.2f} GPa, nu = {m['poisson_hill']:.4f}"
)
print(f"Born mechanically stable: {el.stability['stable']}")
print("\nVoigt 6x6 stiffness tensor C_ij (GPa):")
print(np.array2string(c, precision=2, suppress_small=True))
si.calc.close()
