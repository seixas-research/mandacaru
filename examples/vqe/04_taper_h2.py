"""Z2 qubit tapering: remove the symmetries of the Hamiltonian from the register.

``taper=True`` removes one qubit per independent Z2 symmetry (particle-number parities and any
point-group parity the orbitals carry) and leaves the ground-state energy unchanged.
"""
from ase.build import molecule
from mandacaru import Mandacaru

for taper in (False, True):
    h2 = molecule("H2")
    h2.center(vacuum=3.0)
    h2.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ"}, taper=taper,
                        optimizer={"method": "SLSQP", "maxiter": 200, "tol": 1e-10})
    energy = h2.get_potential_energy()
    print(f"taper={taper!s:5s}: E = {energy:.6f} eV on {h2.calc.n_qubits} qubits")
