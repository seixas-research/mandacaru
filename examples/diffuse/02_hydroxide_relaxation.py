"""Relaxing the hydroxide anion with diffuse shells, confirmed by an energy scan.

OH- holds its extra electron in an orbital much wider than a confined PAW-LCAO-DZP
basis can describe, so `"diffuse": True` adds one wide s and p shell per atom.
Their forces are analytic: the Pulay terms of the tabulated shells take the same path as
every other function's (the Rust gates agree with a reconverged finite difference
to 1.0e-7 eV/Angstrom).  The molecule is relaxed with PBE and ASE's BFGS to
`fmax = 0.05` eV/Angstrom.  A converged relaxation is not evidence that the model binds
at that length, so five energies along the bond, centered on the relaxed length,
then check that it sits at their minimum.

The cell holds the diffuse tails (the `diffuse_box` table of the run log says so):
a box that cut them would raise `RuntimeWarning: the cell cuts ...`, and this script turns
that warning into an error.  The default grid spacing (0.2 Angstrom) is used; the filtered
basis has an egg-box force of about 0.015 eV/Angstrom there, far under `fmax`.
"""
import csv
import os
import warnings

from ase import Atoms
from ase.optimize import BFGS
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

warnings.filterwarnings("error", message="the cell cuts")

atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]])
atoms.set_cell([15.4] * 3)
atoms.center()
atoms.calc = Mandacaru(method="dft", xc="pbe", charge=-1,
                       basis={"name": "PAW-LCAO", "size": "DZP", "diffuse": True},
                       txt=os.path.join(DATA, "hydroxide_relaxation.txt"))

optimizer = BFGS(atoms, trajectory=os.path.join(DATA, "hydroxide_relaxation.traj"))
optimizer.run(fmax=0.05)
relaxed = atoms.get_distance(0, 1)
print(f"relaxed O-H: {relaxed:.4f} Angstrom after {optimizer.get_number_of_steps()} steps")

# The scan reuses the relaxation's calculator, so its energies are on the same grid.
offsets = (-0.04, -0.02, 0.0, 0.02, 0.04)
rows = []
for offset in offsets:
    stretched = atoms.copy()
    stretched.calc = atoms.calc
    stretched.set_distance(0, 1, relaxed + offset, fix=0.5)
    rows.append({"offset_A": offset, "bond_A": relaxed + offset,
                 "energy_eV": stretched.get_potential_energy()})
lowest = min(row["energy_eV"] for row in rows)
for row in rows:
    row["relative_meV"] = 1000.0 * (row["energy_eV"] - lowest)
    print(f"O-H {row['bond_A']:.4f} A  E - E_min = {row['relative_meV']:8.3f} meV")

with open(os.path.join(DATA, "hydroxide_scan.csv"), "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

if rows[2]["relative_meV"] != 0.0:
    raise RuntimeError("the relaxed O-H length is not the lowest of the five scanned lengths")
print("the relaxed length is the energy minimum of the scan (resolution 0.02 Angstrom)")
