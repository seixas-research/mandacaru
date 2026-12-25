"""VASQA simulation set generation and bipartite factor-graph learning example.

Workflow:
1. Run recorded VASQA searches (`screen_insertions=4`, `warm_start=False`) over
   multiple molecular species and bond lengths to assemble a training simulation set
   (`problems/<sha256>.json` + `chains/*.jsonl`).
2. Inspect the bipartite Hamiltonian factor-graph structure recorded in the store
   (qubit vertices V_Q, Pauli-term vertices V_P, typed X/Y/Z bipartite incidence, and
   pool operator readout vertices V_A).
3. Fit the native Rust bipartite message-passing graph neural network (`kinds=("graph",)`,
   `group_by="molecule"`) on the VASQA simulation set and inspect cross-validated
   within-state Spearman correlations against the physics gradient baseline.
4. Evaluate the saved bipartite-graph model (`proposal_model.npz`) with
   `Mandacaru(method="valsqa")` vs. baseline `Mandacaru(method="vasqa")` on a held-out
   molecule.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import molecule

from mandacaru import Mandacaru
from mandacaru.analysis.proposals import MODEL_FILE, fit

DATA = Path(__file__).resolve().parent / "data"
store = Path(os.environ.get("MANDACARU_EXAMPLE_STORE", str(DATA / "bipartite_store")))
store.mkdir(parents=True, exist_ok=True)


def linear_chain(symbols: str, spacings: list[float]) -> Atoms:
    """Build a linear molecule centered inside a 10 Angstrom simulation cell."""
    z = np.concatenate([[0.0], np.cumsum(spacings)])
    z -= z.mean()
    return Atoms(
        symbols,
        positions=[[5.0, 5.0, 5.0 + float(zi)] for zi in z],
        cell=[10.0, 10.0, 10.0],
    )


# 1. Collect recorded VASQA chains across four molecule groups (reuse if already present)
if list((store / "chains").glob("*.jsonl")):
    print(f"Using existing VASQA simulation store at {store}")
else:
    training_specs = (
        ("H2", (0.65, 0.74, 0.90), 1),
        ("LiH", (1.45, 1.60, 1.75), 1),
        ("HBeH", (1.25, 1.35, 1.50), 2),
        ("H4", (0.85, 0.95, 1.10), 3),
    )
    print("== 1. Running multi-system VASQA simulation set (molecules + Subspace-VASQA + Bloch k-space) ==")
    for symbols, distances, n_bonds in training_specs:
        for r in distances:
            atoms = linear_chain(symbols, [r] * n_bonds)
            atoms.calc = Mandacaru(
                method="vasqa",
                basis={"name": "PAW-LCAO", "size": "SZ"},
                grid_spacing=0.20,
                pool="qeb",
                max_steps=16,
                max_length=8,
                warm_start=False,
                screen_insertions=4,
                length_penalty=1e-3,
                record=str(store),
                seed=1,
            )
            energy = atoms.get_potential_energy()
            evals = atoms.calc.result.num_evaluations
            print(f"  {symbols:5s} r={r:.2f} A  E={energy:11.6f} eV  ({evals:4d} evals)")

    h2_sub = linear_chain("H2", [0.85])
    h2_sub.calc = Mandacaru(
        method="subspace-vasqa",
        basis={"name": "PAW-LCAO", "size": "SZ"},
        grid_spacing=0.20,
        pool="qeb",
        num_states=2,
        weights=[0.7, 0.3],
        max_steps=12,
        max_length=4,
        screen_insertions=4,
        record=str(store),
        seed=2,
    )
    print(f"  H2-subspace E0={h2_sub.get_potential_energy():11.6f} eV")

    h2_crystal = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
        cell=np.diag([2.4, 5.0, 5.0]),
        pbc=[True, False, False],
    )
    h2_crystal.calc = Mandacaru(
        method="vasqa",
        basis={"name": "PAW-LCAO", "size": "SZ"},
        grid_spacing=0.20,
        kpts={"size": (2, 1, 1), "gamma": True},
        max_steps=12,
        max_length=4,
        screen_insertions=4,
        record=str(store),
        seed=3,
    )
    print(f"  H2-kspace   E ={h2_crystal.get_potential_energy():11.6f} eV")

# 2. Summarize vertices and X/Y/Z incidence counts of the recorded bipartite graphs
problems = sorted((store / "problems").glob("*.json"))
chains = sorted((store / "chains").glob("*.jsonl"))
counts = {"insert": 0, "delete": 0, "replace": 0, "curvature_rows": 0}
for path in chains:
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        move = row.get("move")
        if move in counts:
            counts[move] += 1
        if row.get("source_curvatures") is not None:
            counts["curvature_rows"] += 1

print("\n== 2. Bipartite factor-graph dataset summary ==")
print(
    f"  Problems: {len(problems)}   Chain files: {len(chains)}   "
    f"Moves={counts['insert']}/{counts['delete']}/{counts['replace']} (curvature={counts['curvature_rows']})"
)
for path in problems[:4]:
    meta = json.loads(path.read_text())
    terms = meta["hamiltonian"]
    edge_counts = tuple(sum(label.count(axis) for label, _, _ in terms) for axis in ("X", "Y", "Z"))
    print(
        f"  {path.stem[:12]}: |V_Q|={meta['num_qubits']:2d} qubits, "
        f"|V_P|={len(terms):4d} Pauli terms, |V_A|={len(meta['pool']):3d} pool ops, "
        f"|E_(X,Y,Z)|={edge_counts}"
    )

# 3. Fit the native Rust bipartite message-passing neural network on the VASQA store
print("\n== 3. Training bipartite message-passing proposal network ==")
model = fit(
    store,
    kinds=("graph",),
    group_by="molecule",
    fractions=(0.5, 1.0),
    seed=0,
    gnn_epochs=40,
    mixing=0.3,
    temperature=1.0,
)
rep = model.report
print(
    f"  kind={model.kind}  ready={model.ready}  "
    f"groups={rep['groups']}  states={rep['states']}  insertions={rep['insertions']}"
)
print(f"  verdict: {rep['reason']}")
for entry in rep.get("curve", []):
    within = entry["within_state"]
    print(
        f"  fraction={entry['fraction']:.2f}  within-state Spearman: "
        f"graph={within.get('graph', {}).get('spearman')}  "
        f"gradient={within.get('gradient', {}).get('spearman')}"
    )
weight_keys = sorted(json.loads(model.native_json)["weights"].keys())
print(f"  bipartite MPNN weight tensors ({len(weight_keys)}): {weight_keys[:6]} ...")

# 4. Compare VALSQA (loaded bipartite graph model) against baseline VASQA on held-out H2O
print("\n== 4. Held-out comparison: VALSQA (bipartite graph) vs VASQA ==")
atoms = molecule("H2O")
atoms.center(vacuum=3.0)
model_path = str(store / MODEL_FILE)
for method, extra in (("vasqa", {}), ("valsqa", {"proposal_model": model_path})):
    atoms.calc = Mandacaru(
        method=method,
        basis={"name": "PAW-LCAO", "size": "SZ"},
        grid_spacing=0.20,
        pool="qeb",
        active_space={"orbitals": {"occupied": 2, "virtual": 2}},
        max_steps=15,
        max_length=8,
        length_penalty=1e-3,
        record=False,
        seed=2,
        **extra,
    )
    energy = atoms.get_potential_energy()
    print(f"  {method:7s}  E={energy:11.6f} eV  ({atoms.calc.result.num_evaluations:4d} evaluations)")
