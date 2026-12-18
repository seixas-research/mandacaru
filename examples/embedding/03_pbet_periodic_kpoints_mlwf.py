"""A localized H2 site in a periodic hydrogen chain, partitioned by maximally localized Wannier functions.

The chain has a 3 x 1 x 1 k mesh. The mesh is the Born-von Karman supercell of three cells, and
the embedding runs there: the Kohn-Sham crystal of the mesh is localized into one Wannier
function per occupied band (starting from an s function at the bond center), the function of the
home cell is the active subsystem A, and the other cells are the environment B. The embedded
Kohn-Sham problem of A recovers the whole crystal (DFT-in-DFT, printed), and ADAPT-VQE then
solves A with its two orbitals in the field of B. The Wannier centers and spreads and the
orthogonality residual are printed and saved to ``data/``.
"""
import json
import os

import numpy as np
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
try:
    os.makedirs(DATA, exist_ok=True)
except OSError:
    pass

chain = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], cell=np.diag([2.96, 3.7, 3.7]), pbc=True)
chain.calc = Mandacaru(
    method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3,
    kpts={"size": (3, 1, 1), "gamma": True}, ansatz="uccsd",
    embedding={"active_atoms": [0, 1], "active_orbitals": 2, "localization": "mlwf",
               "wannier": {"centers": [[0.37, 0.0, 0.0]]}},
    optimizer={"method": "BFGS", "maxiter": 80},
)
# The energy of a periodic run is per primitive cell; the embedding is of the whole mesh.
energy_per_cell = chain.get_potential_energy()
cells = chain.calc.n_supercells
report = chain.calc.result.embedding
whole = report["energy"]["dft_whole_electronic"] + report["energy"]["nuclear"]
print(f"ADAPT-VQE energy of the mesh: {energy_per_cell * cells:.6f} eV on {chain.calc.n_qubits} qubits")
print(f"DFT-in-DFT recovery error: {report['dft_in_dft_energy'] - whole:.2e} Ha")
print("electrons (alpha, beta): A", report["electrons_active"], "B", report["electrons_environment"])
print("orthogonality residual |gA S gB|:", max(report["overlap_residual"]))
for index, function in enumerate(report["mlwf"]["spin_channels"][0]["functions"]):
    print(f"Wannier function {index}: center {np.round(function['center_bohr'], 3)} Bohr, "
          f"spread {function['spread_bohr2']:.3f} Bohr^2, nearest atom {function['nearest_atom']}, "
          f"{'A' if function['active'] else 'B'}")
print(f"image terms: Madelung {report['energy']['madelung']:.4f} Ha, "
      f"quadrupole {report['energy']['quadrupole']:.4f} Ha")

try:
    with open(os.path.join(DATA, "pbet_h2_chain_mlwf.json"), "w") as handle:
        json.dump({"energy_eV": energy_per_cell * cells, "embedding": report}, handle, indent=2)
except OSError:
    pass
