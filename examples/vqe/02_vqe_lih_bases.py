"""LiH with VQE and UCCSD in a numerical (NAO-AE SZ) and a Gaussian (STO-3G) basis."""
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("LiH")
atoms.center(vacuum=3.0)

for name, basis in (("NAO-AE", {"name": "NAO-AE", "size": "SZ"}), ("STO-3G", "STO-3G")):
    atoms.calc = Mandacaru(method="vqe",
                           basis=basis,
                           grid_spacing=0.10,
                           optimizer={"method": "SLSQP", "maxiter": 1000,
                                      "tol": 1e-10})
    energy = atoms.get_potential_energy()
    result = atoms.calc.result
    print(f"{name:6s} HF {result.reference_energy:.6f} eV  "
          f"VQE {energy:.6f} eV  ({atoms.calc.n_qubits} qubits, "
          f"{result.num_parameters} amplitudes)")
