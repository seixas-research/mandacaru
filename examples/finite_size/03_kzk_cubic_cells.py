"""Kwee-Zhang-Krakauer (KZK) correction: a size-dependent LDA on the density of the state.

The fit assumes a cubic cell (``cubic_deviation`` says how far the cell is from one) and is a
functional of extended systems. Where part of the density holds fewer than two electrons in the
cell (``electrons_beyond_gamma``) the low-density branch takes over, and if it carries too much
of the correction, ``reliable`` is false and the calculator warns. A molecule in a box, H2 here,
is such a case: the total is small because two terms of opposite sign cancel, so it is not to be
read as the image term (compare the MPC value). Simple cubic He is run beside it.

Minimal basis and integration level 0, so nothing here is converged with respect to basis or
grid. Results are written to ``data/``.
"""
import json
import os

from ase import Atoms
from ase.units import Hartree
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

records = []
for name, positions, side in (("H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], 5.0),
                              ("H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], 7.0),
                              ("He", [[0.0, 0.0, 0.0]], 3.0),
                              ("He", [[0.0, 0.0, 0.0]], 5.0)):
    atoms = Atoms(name, positions=positions, cell=[side] * 3, pbc=True)
    atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                           optimizer={"method": "SLSQP", "maxiter": 300, "tol": 1e-10})
    energy = atoms.get_potential_energy()
    kzk = atoms.calc.finite_size_correction("kzk")
    mpc = atoms.calc.finite_size_correction("mpc")
    print(f"{name:2s} L = {side:.0f} A: KZK {kzk.correction_per_cell:+.6f} Ha (reliable: {kzk.reliable}, "
          f"{kzk.electrons_beyond_gamma:.3f} of {kzk.n_electrons:.2f} electrons beyond gamma, share "
          f"{kzk.correction_beyond_gamma:+.6f} Ha), MPC {mpc.correction_per_cell:+.6f} Ha")
    print(kzk.summary())
    records.append({"system": name, "side_angstrom": side, "energy_eV": energy,
                    "kzk_correction_eV": kzk.correction_per_cell * Hartree, "kzk_reliable": kzk.reliable,
                    "electrons_beyond_gamma": kzk.electrons_beyond_gamma,
                    "mpc_correction_eV": mpc.correction_per_cell * Hartree})

with open(os.path.join(DATA, "kzk_cubic_cells.json"), "w") as handle:
    json.dump(records, handle, indent=2)
