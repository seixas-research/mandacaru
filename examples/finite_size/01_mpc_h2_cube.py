"""Model periodic Coulomb (MPC) correction of H2 in periodic cubes.

One H2 molecule per cubic cell (NAO SZ, VQE at Gamma) interacts with its own periodic images.
MPC estimates that image term from the one- and two-body density matrices of the converged state;
it is a diagnostic and does not change the energy of the run. The term falls roughly with the
volume of the cell, and the corrected energy approaches that of the molecule. ``shells`` is the
number of lattice translations searched for the minimum image (default 2).

The basis is minimal and the integration grid is the coarsest (level 0) so that the script is
quick: these energies are not converged with respect to basis or grid. Results are written to
``data/``.
"""
import json
import os

from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

records = []
for side in (5.0, 7.0):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], cell=[side] * 3, pbc=True)
    atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                           optimizer={"method": "SLSQP", "maxiter": 300, "tol": 1e-10})
    energy = atoms.get_potential_energy()
    for shells in (2, 3):
        mpc = atoms.calc.finite_size_correction("mpc", shells=shells)
        ev = mpc.in_units("eV")
        print(f"L = {side:.0f} A, shells = {shells}: E = {energy:.6f} eV, MPC {ev.correction_per_cell:+.6f} eV/cell, "
              f"corrected {ev.corrected_energy_per_cell:.6f} eV/cell")
        records.append({"side_angstrom": side, "shells": shells, "energy_eV": energy,
                        "mpc_correction_eV": ev.correction_per_cell,
                        "corrected_energy_eV": ev.corrected_energy_per_cell})
    print(mpc.summary())

with open(os.path.join(DATA, "mpc_h2_cube.json"), "w") as handle:
    json.dump(records, handle, indent=2)
