"""The double-factorized two-body representation of an active space, on LiH.

``two_body`` holds the two-electron integrals of the model as Cholesky factors. With
``"representation": "double-factorized"`` no dense four-index tensor is formed, and eigenpairs
are dropped while a bound on the change of the two-body operator stays at or below
``truncation`` (eV; 0 drops only roundoff). No energy of the model moves by more than that.
"""
from ase.build import molecule
from mandacaru import Mandacaru

reference = None
for two_body in ({"method": "cholesky"},
                 {"method": "cholesky", "representation": "double-factorized", "truncation": 0.0},
                 {"method": "cholesky", "representation": "double-factorized", "truncation": 0.05}):
    atoms = molecule("LiH")
    atoms.center(vacuum=3.5)
    atoms.calc = Mandacaru(method="adapt-vqe",
                           basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                           active_space={"frozen": "auto"}, two_body=two_body,
                           convergence={"gradient": 1e-4})
    energy = atoms.get_potential_energy()
    reference = energy if reference is None else reference
    label = two_body.get("representation", "dense")
    print(f"{label:17s} truncation {two_body.get('truncation', 0.0):.2f} eV: E = {energy:.6f} eV "
          f"(difference {energy - reference:+.2e} eV, {atoms.calc.n_qubits} qubits)")
