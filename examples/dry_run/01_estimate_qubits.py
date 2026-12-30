"""Dry run: the size of the register before any integral is computed.

``estimate_qubits`` counts the basis functions of a geometry: one qubit per spin orbital, two
fewer with ``parity_reduced``. The count is for the full basis; a frozen core or an active space
needs a smaller register, which ``calc.n_qubits`` reports after a run.
"""
from ase.build import molecule
from mandacaru import estimate_qubits

water = molecule("H2O")
water.center(vacuum=3.0)

for label, basis in (("NAO SZ", {"name": "NAO", "size": "SZ"}),
                     ("NAO DZP", {"name": "NAO", "size": "DZP"}),
                     ("cc-pVDZ", "cc-pVDZ")):
    for mapping in ("jordan_wigner", "parity_reduced"):
        estimate = estimate_qubits(water, basis=basis, mapping=mapping)
        print(f"H2O {label:11s} {mapping:15s} {estimate.n_spatial_orbitals:3d} orbitals, "
              f"{estimate.n_qubits:3d} qubits")
