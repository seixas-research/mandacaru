"""Water (H2O) molecule: All Four Partial Charge Methods & External Electric Field.

Computes Mulliken, Hirshfeld, Voronoi, and Bader partial charges on an isolated
H2O molecule, then applies a 3D external electric field E_z = 0.5 V/A and reports
the induced dipole polarization and charge-transfer response.
"""

import os
from ase.build import molecule
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

methods = ["mulliken", "hirshfeld", "voronoi", "bader"]

h2o = molecule("H2O")
h2o.center(vacuum=4.0)
h2o.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "DZP"},
    charge_analysis=methods,
    txt=os.path.join(DATA, "h2o_charges.txt"),
)
e0 = h2o.get_potential_energy()
d0 = h2o.get_dipole_moment()
print(f"H2O (E = 0): total energy = {e0:.6f} eV, dipole_z = {d0[2]:+.4f} e*A")
for m in methods:
    pc = h2o.calc.results["partial_charges"][m]
    print(f"  {m:9s}: q(O)={pc['charges'][0]:+.4f}, q(H1)={pc['charges'][1]:+.4f}, "
          f"q(H2)={pc['charges'][2]:+.4f}, net={pc['net_charge']:+.2e}")

h2o_ef = h2o.copy()
h2o_ef.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "DZP"},
    electric_field=[0.0, 0.0, 0.5],
    charge_analysis=methods,
    txt=os.path.join(DATA, "h2o_efield.txt"),
)
e_ef = h2o_ef.get_potential_energy()
d_ef = h2o_ef.get_dipole_moment()
print(
    f"\nH2O (Ez = 0.5 V/A): total energy = {e_ef:.6f} eV (shift = {e_ef - e0:+.4f} eV), "
    f"induced dipole_z = {d_ef[2] - d0[2]:+.4f} e*A"
)
for m in methods:
    pc = h2o_ef.calc.results["partial_charges"][m]
    print(f"  {m:9s}: q(O)={pc['charges'][0]:+.4f}, q(H1)={pc['charges'][1]:+.4f}, "
          f"q(H2)={pc['charges'][2]:+.4f}, net={pc['net_charge']:+.2e}")
