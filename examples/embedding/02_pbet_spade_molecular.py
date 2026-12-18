"""SPADE partition of a hydrogen-bonded water dimer: the donor water is solved by VQE and ADAPT-VQE.

The occupied orbitals of the whole dimer are rotated by SPADE (singular value decomposition of
their projection on the donor's atomic functions). The cut falls at the largest gap of the singular
values, so no threshold is chosen by hand; the singular values, the gap and the electron counts
of the two subsystems are printed and saved to ``data/``. The acceptor stays in the Kohn-Sham
environment and the Huzinaga projector keeps the two orthogonal.
"""
import json
import os

from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
try:
    os.makedirs(DATA, exist_ok=True)
except OSError:
    pass

# O-H...O hydrogen bond, 3 Angstrom between the oxygens: the donor water is atoms 0, 1, 5.
c1, s1 = 0.2406, 0.9293
positions = [[2.0, 3.0, 3.0], [2.96, 3.0, 3.0], [5.0, 3.0, 3.0], [5.5885, 3.7585, 3.0],
             [5.5885, 2.2415, 3.0], [2.0 - c1, 3.0 + s1, 3.0]]
dimer = Atoms("OHOHHH", positions=[[x + 0.5, y + 1.2, z + 1.2] for x, y, z in positions],
              cell=[7.94] * 3)
basis = {"name": "PAW-LCAO", "size": "SZ"}
embedding = {"active_atoms": [0, 1, 5], "localization": "spade", "frozen": 2, "active_orbitals": 4}

results = {}
for method in ("vqe", "adapt-vqe"):
    atoms = dimer.copy()
    atoms.calc = Mandacaru(method=method, basis=basis, grid_spacing=0.32, embedding=embedding,
                           ansatz="uccsd", optimizer={"method": "BFGS", "maxiter": 100})
    energy = atoms.get_potential_energy()
    report = atoms.calc.result.embedding
    if method == "vqe":
        selection = report["selection"][0]
        print("SPADE singular values:", [round(s, 4) for s in selection["singular_values"]])
        print(f"gap at the cut: {selection['gap']:.4f}; orbitals of A: {selection['active_orbitals']}")
        print("electrons (alpha, beta): A", report["electrons_active"], "B", report["electrons_environment"])
        print("orthogonality residual |gA S gB|:", max(report["overlap_residual"]))
    print(f"{method}: embedded energy {energy:.6f} eV on {atoms.calc.n_qubits} qubits; "
          f"DFT-in-DFT {report['dft_in_dft_energy']:.8f} Ha")
    results[method] = {"energy_eV": energy, "qubits": atoms.calc.n_qubits,
                       "selection": report["selection"], "energy": report["energy"],
                       "dft_in_dft_energy_Ha": report["dft_in_dft_energy"],
                       "electrons_active": report["electrons_active"],
                       "electrons_environment": report["electrons_environment"]}

try:
    with open(os.path.join(DATA, "pbet_spade_water_dimer.json"), "w") as handle:
        json.dump(results, handle, indent=2)
except OSError:
    pass
