"""TETRIS-ADAPT-VQE and Pruned-ADAPT-VQE on frozen-core H2O.

``tetris=True`` appends, in each growth step, every further operator whose qubit support is
disjoint from the ones already taken, so the ansatz grows in fewer steps. ``prune=True`` removes
an operator whose amplitude has become negligible. TETRIS takes more operators in fewer steps.
The growth is capped at ``max_iterations=30`` steps, which the pruned run can reach before the
gradient criterion is met, so its energy is then not fully converged.
"""
from ase.build import molecule
from mandacaru import Mandacaru

for label, options in (("ADAPT", {}), ("TETRIS", {"tetris": True}), ("pruned", {"prune": True})):
    water = molecule("H2O")
    water.center(vacuum=3.0)
    water.calc = Mandacaru(method="adapt-vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                           active_space={"frozen": "auto"}, max_iterations=30,
                           convergence={"gradient": 1e-3}, **options)
    energy = water.get_potential_energy()
    result = water.calc.result
    removed = len(result.pruned_operators) if options.get("prune") else 0
    print(f"{label:6s} E = {energy:.6f} eV, {result.num_operators} operators, {removed} pruned")
