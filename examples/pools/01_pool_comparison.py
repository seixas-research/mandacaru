"""ADAPT-VQE of LiH with each operator pool."""
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("LiH")
atoms.center(vacuum=3.0)

# "singlet" runs on the state vector only: no circuit applies its generators, so the circuit
# profile this run writes by default (at most 12 qubits) is skipped for it, with the reason in
# `result.metrics.reason`.
for pool in ("fermionic", "singlet", "qubit", "qeb", "ceo", "ceo-ovp", "spin-orbit", "spin-orbit-generalized"):
    atoms.calc = Mandacaru(method="adapt-vqe",
                           basis={"name": "PAW-LCAO", "size": "DZ"},
                           grid_spacing=0.25,
                           active_space={"orbitals": 4, "method": "mp2"},
                           pool=pool)
    energy = atoms.get_potential_energy()
    print(f"{pool:24s} E = {energy:.6f} eV  "
          f"({atoms.calc.result.num_operators} operators)")
