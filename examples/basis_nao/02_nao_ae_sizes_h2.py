"""H2 in all-electron numerical atomic orbitals (NAO-AE): each basis size adds functions."""
from ase.build import molecule
from mandacaru import Mandacaru
from mandacaru import estimate_qubits

atoms = molecule("H2")
atoms.center(vacuum=3.0)

for size in ("SZ", "DZ", "DZP", "TZP"):
    basis = {"name": "NAO-AE", "size": size, "onset": 2.5, "width": 1.0}
    qubits = estimate_qubits(atoms, basis=basis).n_qubits
    atoms.calc = Mandacaru(method="rhf", basis=basis, grid_spacing=0.20)
    energy = atoms.get_potential_energy()
    print(f"{size}  E_RHF = {energy:.4f} eV  ({qubits} qubits for a quantum solver)")
