"""Chiesa-Ceperley-Martin-Holzmann (CCMH) correction: bulk, chain and layer, compared with MPC.

CCMH reads the missing ``k = 0`` term from the small-``k`` limit of the structure factor. In a
crystal periodic along all three axes, ``shells`` is the number of reciprocal shells of the fit
(default 3). A chain or a layer truncates the Coulomb interaction across the vacuum, and the
term is then the interaction of the cell's fluctuating dipoles with their periodic images
(``shells`` is the number of multiples of the reciprocal vectors read along the periodic axes,
default 2). Here the H-H bond lies along the chain or in the layer.

``reliable`` is false, with a warning, when the fit is outside its quadratic regime: the number
of that line is then only an estimate. Here that happens for all three systems at a period of
5 Angstrom and for the layer at 7 Angstrom. Minimal basis and integration level 0, so nothing here
is converged with respect to basis or grid. Results are written to ``data/``.
"""
import json
import os

from ase import Atoms
from ase.units import Hartree
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# Period in Angstrom; the non-periodic sides of the chain and the layer are 6 Angstrom.
SYSTEMS = {
    "bulk": lambda a: ([a, a, a], [True, True, True]),
    "chain": lambda a: ([a, 6.0, 6.0], [True, False, False]),
    "layer": lambda a: ([a, a, 6.0], [True, True, False]),
}

records = []
for name, geometry in SYSTEMS.items():
    for period in (5.0, 7.0):
        cell, pbc = geometry(period)
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], cell=cell, pbc=pbc)
        atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                               optimizer={"method": "SLSQP", "maxiter": 300, "tol": 1e-10})
        energy = atoms.get_potential_energy()
        ccmh = atoms.calc.finite_size_correction("ccmh")
        mpc = atoms.calc.finite_size_correction("mpc")
        # The records are in Hartree, the energy of the calculator in eV.
        print(f"{name:5s} {period:.0f} A: E = {energy:.6f} eV, CCMH {ccmh.correction_per_cell:+.6f} Ha "
              f"(reliable: {ccmh.reliable}), MPC {mpc.correction_per_cell:+.6f} Ha")
        records.append({"system": name, "period_angstrom": period, "energy_eV": energy,
                        "ccmh_correction_eV": ccmh.correction_per_cell * Hartree,
                        "ccmh_reliable": ccmh.reliable,
                        "mpc_correction_eV": mpc.correction_per_cell * Hartree})

with open(os.path.join(DATA, "ccmh_bulk_chain_layer.json"), "w") as handle:
    json.dump(records, handle, indent=2)
