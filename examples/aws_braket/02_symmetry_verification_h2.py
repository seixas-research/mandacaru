"""Symmetry verification of a shot-based run on Amazon Braket's local simulator.

``symmetry_verification=True`` discards measured bit strings whose Z2 parities differ from those
of the reference state, at no extra shot cost. It needs counts, so ``shots > 0`` on the Braket
provider. The local simulator is noiseless, so every shot is kept; on a noisy device the wrong
ones are removed. The two energies differ only by shot noise, and 60 COBYLA steps do not converge
the parameters tightly. See ``docs/source/guide/measurement_cost.md``.
"""
from ase.build import molecule
from mandacaru import Mandacaru

for verify in (False, True):
    h2 = molecule("H2")
    h2.center(vacuum=3.0)
    h2.calc = Mandacaru(method="vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.25,
                        device="braket-local", shots=4000, symmetry_verification=verify,
                        optimizer={"method": "COBYLA", "maxiter": 60, "tol": 1e-4})
    print(f"symmetry_verification={verify!s:5s}: E = {h2.get_potential_energy():.4f} eV")
