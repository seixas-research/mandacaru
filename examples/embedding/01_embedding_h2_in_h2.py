"""A hydrogen molecule solved by ADAPT-VQE inside the Kohn-Sham environment of its neighbor."""
from ase import Atoms
from mandacaru import Mandacaru

bohr = 0.529177210903
atoms = Atoms("H4", positions=[[x * bohr, 6 * bohr, 6 * bohr] for x in (4.0, 5.4, 9.4, 10.8)],
              cell=[14 * bohr] * 3)
atoms.calc = Mandacaru(method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3,
                       embedding={"active_atoms": [0, 1], "localization": "pipek-mezey"})

energy = atoms.get_potential_energy()
report = atoms.calc.result.embedding
print(f"Energy: {energy:.6f} eV on {atoms.calc.n_qubits} qubits")
print("electrons of A (alpha, beta):", report["electrons_active"])
print("orthogonality residual:", report["overlap_residual"])
print(f"DFT-in-DFT energy: {report['dft_in_dft_energy']:.8f} Ha")
