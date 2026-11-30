"""HCl in a 20-qubit active space on an IBM Quantum processor, resilience level 2.

System: HCl at r_e = 1.2746 Angstrom (Huber and Herzberg, Constants of Diatomic Molecules,
1979), PAW-LCAO DZP, grid_spacing 0.25.  The PAW-LCAO basis holds the valence only, so there
is no core to freeze: all 8 valence electrons are active, in the 4 occupied and the 6 lowest
virtual orbitals (10 spatial orbitals, 20 qubits, Jordan-Wigner).  Z2 tapering would give 16
qubits and still 816 bases, so it is left off.

Method: ADAPT-VQE capped at one operator.  The operator is chosen classically and exactly at
the Hartree-Fock determinant (the first ADAPT step never measures a gradient): the qubit
double excitation QD(1,11->5,15).  Its angle is optimized with SPSA ON THE PROCESSOR, one job
per energy; nothing is optimized locally and re-measured.  The growth cap is the last step
and the gradient test is off (convergence={"gradient": None}), so the solver does not ask the
processor for the pool's commutators, a measurement that would cost more than every energy of
the run together.

Cost, measured: the circuit transpiles on the pinned qubits of ibm_kingston to 53 CZ gates,
depth 97.  One energy is 4079 Pauli strings in 943 qubit-wise commuting bases (1027 circuits
with the covariance products), and level 2 repeats each circuit once per ZNE noise factor, so
a job is about two thousand circuits.  The double-factorized scheme needs only 55 bases but
158,775 product observables per energy (a job of 97,980 observables once died of memory on
Runtime), so it is not used.  An SPSA iteration costs five jobs, the whole month's quota is 600 s,
and ITERATIONS = 0, the starting angle alone (two jobs), is the optimization that fits the
quota.  The jobs of the run and what they billed are in data/hcl_20q_ibm_level2_job.json.

Local arms (--local): the converged ADAPT-VQE of the state vector (the reference, an upper
bound of the exact ground energy of the 20-qubit space), the exact one-operator optimum, and
the same call on the local noiseless sampled device.  The same call on fake_kingston was not
run: its 156-qubit noise model needs more than 3.5 GB before the first circuit.

    python 06_hcl_20q_ibm_level2.py            read the saved data, print the table, plot
    python 06_hcl_20q_ibm_level2.py --local    the local arms
    python 06_hcl_20q_ibm_level2.py --submit   spend QPU time; refuses unless the budget fits

The data files are written once and never overwritten: they are paid hardware data.
"""
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TABLE = os.path.join(DATA, "hcl_20q_ibm_level2_linear.csv")
JOB = os.path.join(DATA, "hcl_20q_ibm_level2_linear_job.json")
LOCAL = os.path.join(DATA, "hcl_20q_local.csv")
PLOT = os.path.join(DATA, "hcl_20q_compare.png")

BACKEND = "ibm_kingston"
# A connected line of 20 qubits chosen from the calibration (mean readout error 0.8 percent,
# worst CZ error 0.27 percent) and read back live before the run: 0.6 percent flips of |0>
# and 1.2 percent of |1> on average, 4 percent at worst.
QUBITS = [117, 105, 106, 107, 108, 109, 110, 111, 98, 91, 90, 89, 78, 69, 68, 67, 57, 47, 46, 45]
SHOTS = 16                  # per basis; Runtime runs at least 64 per circuit instance
ITERATIONS = 0              # SPSA iterations: 2 jobs for 0, then 2 * ITERATIONS + 3
JOB_SECONDS = 150           # max_execution_time: Runtime cancels any job that overruns
QUOTA_FRACTION = 0.7        # the run may spend at most this share of the remaining quota
MIN_REMAINING = 60          # below this many seconds nothing is submitted
ESTIMATOR_OPTIONS = {"resilience_level": 2, "max_execution_time": JOB_SECONDS,
                     "resilience": {"zne": {"noise_factors": (1, 3), "extrapolator": "linear"}}}
JOBS = 2 if ITERATIONS == 0 else 2 * ITERATIONS + 3


def calculator(device="AER_simulator", shots=0, **extra):
    """The one call every arm makes; only the device, the shots and the optimizer change."""
    atoms = Atoms("HCl", positions=[[0, 0, 0], [0, 0, 1.2746]])
    atoms.center(vacuum=3.0)
    options = dict(method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "DZP"},
                   grid_spacing=0.25, atomic_units=True,
                   active_space={"orbitals": {"occupied": 4, "virtual": 6}},
                   pool="qeb", max_iterations=1, convergence={"gradient": None, "energy": 1e-3})
    if shots:
        options.update(device=device, shots=shots,
                       optimizer={"method": "SPSA", "maxiter": ITERATIONS, "tol": None},
                       measurement_budget={"observables": 30_000, "bases": 1_100})
        # The processor gets one job per energy under a run budget; the local simulator
        # holds a bounded number of circuits at a time.
        options["backend_options"] = (
            {"physical_qubits": QUBITS, "run_budget": {"jobs": JOBS},
             "estimator_options": dict(ESTIMATOR_OPTIONS)}
            if device == BACKEND else {"max_bases_per_job": 20})
    options.update(extra)
    atoms.calc = Mandacaru(**options)
    return atoms


def row(arm, atoms, exact_at_angles=""):
    """One table row of a finished run (energies in Hartree)."""
    result = atoms.calc.result
    angles = [str(angle) for angle in result.optimal_parameters]
    return {"arm": arm, "energy_Ha": result.energy_hartree, "std_Ha": result.energy_error or "",
            "exact_at_angles_Ha": exact_at_angles,
            "angles": " ".join(angles) if len(angles) < 4 else f"{len(angles)} angles",
            "evaluations": result.num_evaluations}


def exact_at(exact, atoms):
    """The exact energy of the one-operator state at the angles ``atoms`` ended with."""
    angles = [float(angle) for angle in atoms.calc.result.optimal_parameters]
    return exact.calc.problem.evaluate(angles, indices=exact.calc.solver.raw["indices"],
                                       trotter=True)["energy_ha"]


def write_new(path, rows):
    with open(path, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def local_arms():
    """The references and the local simulation of the processor's call."""
    converged = calculator(max_iterations=300, pool="fermionic",
                           convergence={"gradient": 1e-4, "energy": None})
    converged.get_potential_energy()
    exact = calculator()
    exact.get_potential_energy()
    sampled = calculator("AER_simulator", SHOTS)
    sampled.get_potential_energy()
    write_new(LOCAL, [row("converged ADAPT (reference)", converged), row("exact, one operator", exact),
                      row("sampled, noiseless", sampled, exact_at(exact, sampled))])


def submit():
    """The hardware run: quota check, the bounded optimization, the usage ledger."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    if not os.path.exists(LOCAL):
        raise SystemExit("run --local first: the table compares the processor with its references")
    for path in (JOB, TABLE):
        if os.path.exists(path):
            raise SystemExit(f"{path} exists: paid data is never overwritten")
    service = QiskitRuntimeService()
    before = service.usage()["usage_remaining_seconds"]
    if before < MIN_REMAINING:
        raise SystemExit(f"only {before} s of quota remain: nothing submitted")
    if JOBS * JOB_SECONDS > QUOTA_FRACTION * before:
        raise SystemExit(f"{JOBS} jobs of up to {JOB_SECONDS} s exceed {QUOTA_FRACTION:.0%} of "
                         f"the {before} s remaining: lower ITERATIONS or JOB_SECONDS")
    exact = calculator()
    exact.get_potential_energy()
    atoms = calculator(BACKEND, SHOTS)
    provider = atoms.calc.provider
    failure = None
    try:
        atoms.get_potential_energy()
    except Exception as error:  # the jobs already paid for are recorded before it is raised
        failure = f"{type(error).__name__}: {error}"
    after = service.usage()["usage_remaining_seconds"]
    with open(JOB, "x") as handle:
        json.dump({"backend": BACKEND, "physical_qubits": QUBITS, "shots_per_basis": SHOTS,
                   "iterations": ITERATIONS, "estimator_options": ESTIMATOR_OPTIONS,
                   "failure": failure, "run_usage": provider.run_usage(), "quota_before_s": before,
                   "quota_after_s": after,
                   "jobs": [{"job_id": job.job_id(), "metrics": job.metrics()}
                            for job in provider.run_jobs]}, handle, indent=2, default=str)
    if failure is not None:
        raise SystemExit(failure)
    write_new(TABLE, [*read(LOCAL), row(f"{BACKEND}, level 2", atoms, exact_at(exact, atoms))])


def report():
    rows = read(TABLE)
    reference = float(rows[0]["energy_Ha"])
    print(f"{'arm':30s} {'E (Ha)':>13s} {'std (Ha)':>9s} {'E - ref (mHa)':>14s} {'exact at angles':>16s}")
    for r in rows:
        std = f"{float(r['std_Ha']):9.4f}" if r["std_Ha"] else " " * 9
        exact = f"{float(r['exact_at_angles_Ha']):16.6f}" if r["exact_at_angles_Ha"] else " " * 16
        print(f"{r['arm']:30s} {float(r['energy_Ha']):13.6f} {std} "
              f"{1000 * (float(r['energy_Ha']) - reference):14.2f} {exact}")
    plt.figure(figsize=(8, 3.5))
    plt.barh([r["arm"] for r in rows],
             [1000 * (float(r["energy_Ha"]) - reference) for r in rows],
             xerr=[1000 * float(r["std_Ha"]) if r["std_Ha"] else 0.0 for r in rows], capsize=3)
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("energy minus the converged local reference (mHa)")
    plt.tight_layout()
    plt.savefig(PLOT, dpi=150)


if __name__ == "__main__":
    if "--local" in sys.argv:
        local_arms()
    elif "--submit" in sys.argv:
        submit()
    else:
        report()
