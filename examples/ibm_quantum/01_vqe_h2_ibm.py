"""VQE of H2 on an IBM Quantum processor.

The fake backend rehearses the run locally with the processor's noise model.
Set DEVICE to "ibm_kingston" to submit it to the real processor.

A submission is bounded twice before it is queued: ``measurement_budget`` refuses
an oversized job, and the run budget (``run_budget``, on by default for an
``ibm_*`` device) caps the jobs of the whole optimization, one per energy
evaluation.  ``max_execution_time`` makes Runtime cancel any single job that
overruns.  Check ``QiskitRuntimeService().usage()`` against the monthly quota
before a real submission.
"""
from ase.build import molecule
from mandacaru import Mandacaru

DEVICE = "fake_kingston"

atoms = molecule("H2")
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(method="vqe",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25,
                       mapping="parity_reduced",
                       device=DEVICE,
                       shots=4096,
                       optimizer={"method": "COBYLA", "maxiter": 30, "tol": 1e-3},
                       measurement_budget={"observables": 50_000, "bases": 10_000},
                       backend_options={"physical_qubits": [0, 1],
                                        "run_budget": {"jobs": 120},
                                        "estimator_options": {"max_execution_time": 60}})

energy = atoms.get_potential_energy()
print(f"{DEVICE}: E = {energy:.4f} eV on {atoms.calc.n_qubits} qubits, "
      f"spent {atoms.calc.provider.run_usage()}")
