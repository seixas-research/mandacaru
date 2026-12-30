"""ADAPT-VQE with and without re-optimizing every parameter (``quenching``).

By default (``quenching=True``) every growth step re-optimizes the whole ansatz.
``quenching=False`` optimizes only the newly appended parameters and freezes the earlier ones:
each step is cheaper, and the energy is an upper bound to the joint optimization's. Both runs stop
at 12 growth steps, before the gradient criterion, so neither is converged.
"""
from ase.build import molecule
from mandacaru import Mandacaru

for quenching in (True, False):
    water = molecule("H2O")
    water.center(vacuum=3.0)
    water.calc = Mandacaru(method="adapt-vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                           active_space={"frozen": "auto"}, quenching=quenching, max_iterations=12,
                           convergence={"gradient": 1e-3})
    energy = water.get_potential_energy()
    print(f"quenching={quenching!s:5s}: E = {energy:.6f} eV, {water.calc.result.num_operators} operators")
