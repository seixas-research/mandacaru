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
Runtime), so it is not used.  A job bills about 49 QPU s, an SPSA iteration costs five jobs, and
the whole month's quota is 600 s: the optimization that fits is none (SPSA with maxiter 0), the
starting angle alone, where the ansatz is the Hartree-Fock determinant.  What was delivered is therefore
the Hartree-Fock energy of the 20-qubit space on the processor, against the simulators
(data/hcl_20q_hf_compare.csv); no SPSA step was run on the hardware.

What the paid jobs showed (data/hcl_20q_ibm_level2_job.json records the first):
  * ZNE with the default extrapolator on two noise factors and 16 shots diverges: 5201 of the
    24,207 extrapolated values of one job were NaN or infinite and the finite ones reached 1e7,
    so Mandacaru refuses them by name (it accepts any finite value, past +-1 included).
  * extrapolator "linear" gives finite values (largest 1.16), and its two jobs give the
    Hartree-Fock energy to the shot noise (0.08 to 0.10 Ha).
  * max_execution_time counts more than the QPU bill: a job billing 49 s was cancelled at a cap
    of 60 s.

Local arms (--local): the converged ADAPT-VQE of the state vector (the reference, an upper
bound of the exact ground energy of the 20-qubit space), the exact one-operator optimum, and
the same call on the local noiseless sampled device.  The same call on fake_kingston was not
run: its 156-qubit noise model needs more than 3.5 GB before the first circuit.

    python 06_hcl_20q_ibm_level2.py            read the saved data, print the table, plot (never submits)
    python 06_hcl_20q_ibm_level2.py --out DIR  the same, writing the plot into DIR
    python 06_hcl_20q_ibm_level2.py --local    the local arms
    python 06_hcl_20q_ibm_level2.py --submit --cap SECONDS   spend QPU time (see below)

The files in data/ are paid hardware data: they are written once and never overwritten.  The
plot is written into data/ only when it is not there yet (otherwise name another folder with
--out).  The table it prints is read from data/hcl_20q_hf_compare.csv as stored, including its
error column; the script computes nothing.

--submit refuses by name while ANY file of the earlier runs exists (the two job records
hcl_20q_ibm_level2_job.json and hcl_20q_ibm_level2_linear_job.json, hcl_20q_hf_compare.csv, and the
files a successful submission writes), so a checkout that holds the paid data cannot spend quota
again.  It also refuses without --cap: Runtime gives no usage estimate before a job exists
(`job.usage_estimation` reads a submitted job, and its estimate overran the bill 4.4 to 5.5 times
on the LiH jobs), so the one per-job limit that Runtime itself enforces is max_execution_time,
which this script sets to the cap.  The cap counts more than the bill (see above), so a job that
bills 49 s needs a cap of about 100 s.  A cap above 100 s, or a quota below 374 s (the 174 s
reserve and the two jobs at that cap), is refused too, so the reserve holds for any cap it accepts.
"""
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TABLE = os.path.join(DATA, "hcl_20q_ibm_level2_zne_linear.csv")
JOB = os.path.join(DATA, "hcl_20q_ibm_level2_zne_linear_job.json")
LOCAL = os.path.join(DATA, "hcl_20q_local.csv")
HF = os.path.join(DATA, "hcl_20q_hf_compare.csv")
PLOT = "hcl_20q_hf_compare.png"
# Everything a submission of this script, or of its earlier versions, paid for or derived from it.
PAID = [os.path.join(DATA, name) for name in (
    "hcl_20q_ibm_level2_job.json", "hcl_20q_ibm_level2_linear_job.json", "hcl_20q_hf_compare.csv",
    os.path.basename(JOB), os.path.basename(TABLE))]

BACKEND = "ibm_kingston"
# A connected line of 20 qubits chosen from the calibration (mean readout error 0.8 percent,
# worst CZ error 0.27 percent) and read back live before the run: 0.6 percent flips of |0>
# and 1.2 percent of |1> on average, 4 percent at worst.
QUBITS = [117, 105, 106, 107, 108, 109, 110, 111, 98, 91, 90, 89, 78, 69, 68, 67, 57, 47, 46, 45]
SHOTS = 16                  # per basis; Runtime runs at least 64 per circuit instance
JOBS = 2                    # the run budget's jobs: what this script counted for no SPSA iteration
JOB_LIMIT = 100             # seconds: the largest cap --submit accepts (a job billing 49 s was cancelled at
                            # a cap of 60 and ran at 100, so a smaller cap wastes the job)
QUOTA_FLOOR = 374           # seconds: nothing is submitted below this much quota (the 174 s reserve,
                            # 30 percent of the 579 s at the start, and the JOBS jobs at the largest cap)


def estimator_options(cap):
    """Runtime's options: level 2, linear ZNE, and the cap as ``max_execution_time``, with which
    Runtime cancels a job that overruns (a job that billed 49 QPU s was cancelled at a cap of 60)."""
    return {"resilience_level": 2, "max_execution_time": cap,
            "resilience": {"zne": {"noise_factors": (1, 3), "extrapolator": "linear"}}}


def calculator(device="AER_simulator", shots=0, cap=None, **extra):
    """The one call every arm makes; only the device, the shots and the optimizer change.
    ``cap`` is the processor's ``max_execution_time`` (only ``BACKEND`` reads it)."""
    atoms = Atoms("HCl", positions=[[0, 0, 0], [0, 0, 1.2746]])
    atoms.center(vacuum=3.0)
    options = dict(method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "DZP"},
                   grid_spacing=0.25, atomic_units=True,
                   active_space={"orbitals": {"occupied": 4, "virtual": 6}},
                   pool="qeb", max_iterations=1, convergence={"gradient": None, "energy": 1e-3})
    if shots:
        options.update(device=device, shots=shots,
                       optimizer={"method": "SPSA", "maxiter": 0, "tol": None},
                       measurement_budget={"observables": 30_000, "bases": 1_100})
        # The processor gets one job per energy under a run budget; the local simulator
        # holds a bounded number of circuits at a time.
        options["backend_options"] = (
            {"physical_qubits": QUBITS, "run_budget": {"jobs": JOBS},
             "estimator_options": estimator_options(cap)}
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


def submit(cap):
    """The hardware run: refusals by name, the quota check, the energy on the processor, the ledger."""
    present = [path for path in PAID if os.path.exists(path)]
    if present:
        raise SystemExit("paid hardware data exists, nothing is submitted: "
                         + ", ".join(os.path.basename(path) for path in present))
    if cap is None:
        raise SystemExit("--cap SECONDS is required, nothing is submitted: Runtime gives no usage "
                         "estimate before a job exists (job.usage_estimation reads a submitted job, "
                         "and it overran the bill 4.4 to 5.5 times on the LiH jobs), so the per-job "
                         "limit is the max_execution_time that Runtime itself enforces, which is "
                         "the cap you pass")
    if cap > JOB_LIMIT:
        raise SystemExit(f"the cap is {cap} s, above the {JOB_LIMIT} s limit per job: nothing submitted")
    if not os.path.exists(LOCAL):
        raise SystemExit("run --local first: the table compares the processor with its references")
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()
    before = service.usage()["usage_remaining_seconds"]
    if before < QUOTA_FLOOR:
        raise SystemExit(f"{before} s of quota remain, under the {QUOTA_FLOOR} s floor: nothing submitted")
    exact = calculator()
    exact.get_potential_energy()
    atoms = calculator(BACKEND, SHOTS, cap)
    provider = atoms.calc.provider
    failure = None
    try:
        atoms.get_potential_energy()
    except Exception as error:  # the jobs already paid for are recorded before it is raised
        failure = f"{type(error).__name__}: {error}"
    after = service.usage()["usage_remaining_seconds"]
    with open(JOB, "x") as handle:
        json.dump({"backend": BACKEND, "physical_qubits": QUBITS, "shots_per_basis": SHOTS,
                   "estimator_options": estimator_options(cap),
                   "failure": failure, "run_usage": provider.run_usage(), "quota_before_s": before,
                   "quota_after_s": after,
                   "jobs": [{"job_id": job.job_id(), "usage_estimation": job.usage_estimation,
                             "metrics": job.metrics()}
                            for job in provider.run_jobs]}, handle, indent=2, default=str)
    if failure is not None:
        raise SystemExit(failure)
    write_new(TABLE, [*read(LOCAL), row(f"{BACKEND}, level 2", atoms, exact_at(exact, atoms))])


def report(out=DATA):
    """The Hartree-Fock energy on the processor against the simulators: read, never submitted.

    Every number is read from ``hcl_20q_hf_compare.csv`` as it is stored (the error column
    included); nothing is computed here.  The plot goes to ``out``, and only when it is not there."""
    rows = read(HF)
    print(f"{'arm':56s} {'E (Ha)':>11s} {'std (Ha)':>9s} {'error (mHa)':>12s}")
    measured = [r for r in rows if r["energy_Ha"]]
    for r in rows:
        if r["energy_Ha"]:
            std = f"{float(r['std_Ha']):9.4f}" if r["std_Ha"] else " " * 9
            print(f"{r['arm']:56s} {float(r['energy_Ha']):11.6f} {std} {float(r['error_vs_exact_mHa']):12.2f}")
        else:
            print(f"{r['arm']:56s} {r['note']}")
    path = os.path.join(out, PLOT)
    if os.path.exists(path):
        print(f"{path} exists: the plot was not rewritten (pass --out DIR to write it elsewhere)")
        return
    plt.figure(figsize=(8, 3.5))
    plt.errorbar([float(r["energy_Ha"]) for r in measured], [f"{r['arm'][:34]} {r['job_id'][:7]}" for r in measured],
                 xerr=[float(r["std_Ha"]) if r["std_Ha"] else 0.0 for r in measured], fmt="o", capsize=3)
    plt.axvline(float(rows[0]["energy_Ha"]), color="k", lw=0.8, label="exact Hartree-Fock energy of the active space")
    plt.xlabel("energy of the Hartree-Fock determinant (Ha)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)


if __name__ == "__main__":
    if "--local" in sys.argv:
        local_arms()
    elif "--submit" in sys.argv:
        cap = int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else None
        submit(cap)
    else:
        report(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else DATA)
