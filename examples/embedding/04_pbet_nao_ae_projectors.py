"""Projection-Based Embedding Theory (PBET) with NAO-AE: Huzinaga vs Manby-Miller projectors.

Compares the shifted Huzinaga projector and the Manby-Miller level-shift projector
(mu = 10^6 Ha) on an all-electron NAO-AE crystal (He2) partitioned with SPADE localization,
verifying strict Pauli orthogonality and matching embedded VQE energies.
"""

from __future__ import annotations

import os
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.units import BOHR_TO_ANGSTROM

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

he2 = Atoms(
    "He2",
    positions=[[1.6, 1.6, 2.5 * BOHR_TO_ANGSTROM], [1.6, 1.6, 8.5 * BOHR_TO_ANGSTROM]],
    cell=[3.2, 3.2, 11.0 * BOHR_TO_ANGSTROM],
    pbc=True,
)
basis = {"name": "NAO-AE", "size": "DZ", "integration_level": 0}

configs = (
    ("huzinaga", {"active_atoms": [0], "xc": "lda", "localization": "spade", "projector": "huzinaga"}),
    ("manby-miller", {
        "active_atoms": [0], "xc": "lda", "localization": "spade",
        "projector": "manby-miller", "level_shift": 1e6,
    }),
)

energies = {}
for name, emb in configs:
    atoms = he2.copy()
    atoms.calc = Mandacaru(
        method="vqe",
        basis=basis,
        kpts=(1, 1, 1),
        embedding=emb,
        txt=os.path.join(DATA, f"pbet_nao_ae_{name}.txt"),
    )
    e = atoms.get_potential_energy()
    diag = atoms.calc.result.embedding
    energies[name] = e
    print(
        f"{name:14s}: E = {e:.6f} eV | active_orb={diag['space_orbitals']}, "
        f"env_orb={diag['environment_orbitals']} | "
        f"proj_res={diag['projector_residual']:.2e} | converged={diag['embedded_scf_converged']}"
    )
    atoms.calc.close()

print(f"|E(Huzinaga) - E(Manby-Miller)| = {abs(energies['huzinaga'] - energies['manby-miller']) * 1e3:.4f} meV")
