"""Finite-size corrections per primitive cell: a k mesh and a real-space supercell.

1. A crystal of one H atom per cell, stretched along x, on a Gamma-centered 2 x 1 x 1 mesh
   (ADAPT-VQE on the NAO crystal). The corrections are those of the Born-von Karman supercell
   of two cells; ``correction_per_cell`` divides them by the two cells and
   ``corrected_energy_per_cell`` adds that to the energy per cell of the run.
2. H2 in a cube on the real-space supercell of a Gaussian basis (``crystal_orbitals="real-space"``),
   the route the PAW-LCAO and Gaussian bases take.

A two-point mesh, a minimal basis and coarse grids: neither energy is converged. Results are
written to ``data/``.
"""
import json
import os

from ase import Atoms
from ase.units import Hartree
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)


def report(label, atoms):
    energy = atoms.get_potential_energy()
    record = {"run": label, "energy_per_cell_eV": energy}
    print(f"{label}: E/cell = {energy:.6f} eV")
    for scheme in ("mpc", "ccmh", "kzk"):
        result = atoms.calc.finite_size_correction(scheme)
        print(f"  {scheme:4s} {result.correction:+.6f} Ha per supercell of {result.n_cells} cell(s), "
              f"{result.correction_per_cell:+.6f} Ha/cell, corrected "
              f"{result.corrected_energy_per_cell * Hartree:.6f} eV/cell")
        record[f"{scheme}_correction_per_cell_eV"] = result.correction_per_cell * Hartree
        record["n_cells"] = result.n_cells
    return record


chain = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[1.8, 4.0, 4.0], pbc=True)
chain.calc = Mandacaru(method="adapt-vqe", basis={"name": "NAO", "size": "SZ"},
                       kpts={"size": (2, 1, 1), "gamma": True},
                       optimizer={"method": "SLSQP", "maxiter": 300, "tol": 1e-10})

box = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], cell=[6.0] * 3, pbc=True)
box.calc = Mandacaru(method="vqe", crystal_orbitals="real-space", basis="sto-3g", grid_spacing=0.4,
                     optimizer={"method": "SLSQP", "maxiter": 300, "tol": 1e-10})

records = [report("H, 2 x 1 x 1 mesh, NAO SZ", chain), report("H2, real-space supercell, STO-3G", box)]

with open(os.path.join(DATA, "kmesh_and_supercell.json"), "w") as handle:
    json.dump(records, handle, indent=2)
