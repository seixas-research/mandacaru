"""The double-factorized measurement of the energy, on shots.

``measurement_scheme="double-factorized"`` measures the energy of a molecule in ``L + 1`` bases
(one per leaf of the double factorization of the integrals, after a short network of Givens
rotations) instead of the qubit-wise commuting groups of the default ``"qwc"``. Each basis is its
own circuit, so an energy costs ``(L + 1) x shots`` shots. The first run is the exact state vector,
for reference; the two shot runs use Amazon Braket's noiseless local simulator. Their errors come
from shot noise and from 40 COBYLA steps that do not converge the parameters under that noise. On a
molecule as small as H2 the scheme saves nothing. See ``docs/source/guide/measurement_cost.md``.
"""
from ase.build import molecule
from mandacaru import Mandacaru

h2 = molecule("H2")
h2.center(vacuum=3.0)
h2.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                    optimizer={"method": "SLSQP", "maxiter": 200, "tol": 1e-10})
print(f"{'state vector':17s}: E = {h2.get_potential_energy():.4f} eV")

for scheme in ("qwc", "double-factorized"):
    h2 = molecule("H2")
    h2.center(vacuum=3.0)
    h2.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                        device="braket-local", shots=4000, measurement_scheme=scheme,
                        optimizer={"method": "COBYLA", "maxiter": 40, "tol": 1e-3})
    print(f"{scheme:17s}: E = {h2.get_potential_energy():.4f} eV")
