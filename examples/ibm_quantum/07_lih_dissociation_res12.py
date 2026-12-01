"""LiH dissociation curve on an IBM Quantum processor: simulator, resilience level 1, level 2.

System: LiH, PAW-LCAO DZP, grid_spacing 0.25, six Li-H distances from 1.2 to 3.0 Angstrom
(the equilibrium, near 1.6, is one of them).  The PAW-LCAO basis holds the valence only: the
Li 1s sits in the dataset core, so there is no core orbital left to freeze and the 2 valence
electrons are the active ones.  The active space is those 2 electrons in the 3 lowest spatial
orbitals (`active_space={"orbitals": 3}`): 6 qubits, Jordan-Wigner, 118 Pauli strings in 30
qubit-wise commuting bases up to 1.6 Angstrom and 62 strings in 21 bases from 2.0 (153 bases
for the six).  Z2 tapering would save only 2 qubits and 5 bases here, so it is left off.

What the processor measures: the energy of the reference (Hartree-Fock) determinant of that
space at each distance, one Estimator PUB per distance, ALL SIX IN ONE JOB per resilience level
(two jobs in all).  Nothing is optimized on the processor and nothing is optimized locally and
re-measured.  The exact curve and the two IBM curves go through the same call, `QiskitProvider.energy_batch`:

  * simulator, exact: the local state-vector estimator (it must equal Mandacaru's own energy);
  * simulator, sampled: Mandacaru's own noiseless Aer run (`device="AER_simulator"`) at the same
    shots, energy and standard error from its result;
  * IBM level 1: Runtime `resilience_level=1` (measurement twirling and TREX readout
    mitigation);
  * IBM level 2: `resilience_level=2` with zero-noise extrapolation at noise factors (1, 3) and
    the LINEAR extrapolator (the default exponential one diverged on 16-shot HCl data).

Honest limit of the design: a bare reference determinant is X gates and a basis rotation per
qubit, so the transpiled circuit has no two-qubit gate.  The gate-folding noise amplification of
ZNE has nothing to amplify, level 2 repeats the same circuit at factors 1 and 3, and its
extrapolation can only add variance.  What the comparison measures is readout and twirling.
Runtime reports no standard error (NaN) for a linearly extrapolated energy, so the level 2
curve is drawn without error bars.  Its energies are in the job record; the values and errors that
Runtime does report for each distance (`evs`, `stds`, and for level 2 the per-noise-factor
`evs_noise_factors` and `stds_noise_factors`, read back from both jobs) are in
`lih_paw_dzp_res12_noise_factors.json`.

Cost: the two jobs billed 22 s (level 1) and 33 s (level 2; it runs every circuit twice).
Runtime's own `usage_estimation` was 96 s and 182 s for them (4.4 and 5.5 times the bill, and 1.42
times on a September LiH job), and it exists only once a job has been created
(`job.usage_estimation` reads a submitted job), so nothing can be gated on it before the
submission.  `--submit` therefore refuses without `--cap SECONDS` and passes the cap to Runtime as
`max_execution_time`, the one per-job limit that Runtime itself enforces (it cancels a job that
overruns; the cap counts more than the bill, a 49 s HCl job was cancelled at a cap of 60).  It
also refuses a cap above 50 s (the order's limit per job) and a quota below the 224 s floor (the
174 s reserve and one job of 50 s), so the reserve holds for any cap it accepts.
The record keeps Runtime's `usage_estimation` and the quota before and after the job.

    python 07_lih_dissociation_res12.py              read the saved data, write the CSV and the plot
    python 07_lih_dissociation_res12.py --out DIR    the same, writing the CSV and the plot into DIR
    python 07_lih_dissociation_res12.py --local      the PAW calculations and the simulator curves
    python 07_lih_dissociation_res12.py --submit 1 --cap SECONDS   spend QPU time: the level 1 job
    python 07_lih_dissociation_res12.py --submit 2 --cap SECONDS   spend QPU time: the level 2 job (needs level 1)

The job records in data/ are paid hardware data.  The combined `lih_paw_dzp_res12_jobs.json` of
the first two submissions (both levels) is read and never touched.  A later submission writes its
level's record to a file of its own, `lih_paw_dzp_res12_level<N>_job.json`, opened for creation
only, so it cannot rewrite any other record; the reader merges all of them.  The CSV and the plot
are written into data/ only when they are not there yet.
"""
import csv
import json
import math
import os
import sys

import matplotlib.pyplot as plt
from ase import Atoms
from mandacaru import Mandacaru
from mandacaru.core import PauliSum

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STEM = os.path.join(DATA, "lih_paw_dzp_res12")
LOCAL, JOBS = STEM + "_local.csv", STEM + "_jobs.json"    # JOBS: the combined record of the first two jobs
TABLE, PLOT = "lih_paw_dzp_res12.csv", "lih_paw_dzp_res12.png"    # written into --out, only when absent

DISTANCES = (1.2, 1.4, 1.6, 2.0, 2.5, 3.0)      # Angstrom
SHOTS = 256                                     # per basis; 4 randomizations of 64 shots each
BACKEND = "ibm_kingston"
# Six qubits of the line that the HCl run read back live (0.6 percent flips of |0> and 1.2 percent
# of |1> on average); the circuit has no two-qubit gate, so the line only fixes which qubits read.
QUBITS = [117, 105, 106, 107, 108, 109]
# Runtime's options per level; --cap adds max_execution_time, with which Runtime cancels an overrun.
LEVELS = {1: {"resilience_level": 1},
          2: {"resilience_level": 2,
              "resilience": {"zne": {"noise_factors": (1, 3), "extrapolator": "linear"}}}}
JOB_LIMIT = 50          # seconds: the largest cap --submit accepts (the order's limit per job)
QUOTA_FLOOR = 224       # seconds: nothing is submitted below this much quota (the 174 s reserve and a 50 s job)


def level_path(level):
    """The record of one level's job, written once, for the submissions after the first two."""
    return f"{STEM}_level{level}_job.json"


def records():
    """Every job record, merged: the combined file of the first two submissions and one file per level.
    A level recorded twice is refused."""
    merged = {}
    for path in [JOBS, *(level_path(level) for level in LEVELS)]:
        if os.path.exists(path):
            with open(path) as handle:
                for key, record in json.load(handle).items():
                    if key in merged:
                        raise ValueError(f"{key} is recorded twice ({os.path.basename(path)} and an earlier file)")
                    merged[key] = record
    return merged


def calculator(distance, device=None, backend_options=None):
    """The one call every arm makes: only the device and its options change.

    ``device=None`` is the exact local circuit run (no shots); a device gets ``SHOTS`` per basis.
    ``max_iterations=0`` keeps the ansatz empty, so the state is the reference determinant."""
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, distance]])
    atoms.center(vacuum=4.0)
    options = dict(method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "DZP"}, grid_spacing=0.25,
                   atomic_units=True, active_space={"orbitals": 3}, pool="qeb", max_iterations=0,
                   convergence={"gradient": None, "energy": 1e-3})
    if device is None:
        options.update(execute_circuits=True)
    else:
        options.update(device=device, shots=SHOTS, backend_options=backend_options or {},
                       optimizer={"method": "SPSA", "maxiter": 0, "tol": None})
    atoms.calc = Mandacaru(**options)
    return atoms


def register(atoms):
    """``(n_qubits, reference qubits, Hamiltonian)`` of a finished calculation, in Hartree."""
    problem = atoms.calc.problem
    return (problem.num_qubits, list(problem.reference_qubits),
            PauliSum({label: complex(re, im) for label, re, im in problem.hamiltonian_terms},
                     num_qubits=problem.num_qubits))


def write(path, rows):
    """Write a CSV that must not exist yet: a file in data/ is never overwritten."""
    with open(path, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def measure(provider, registers):
    """``[(energy, std)]`` of the reference determinant at every distance: one job, one result path."""
    n_qubits, reference, _ = registers[0]
    energies = provider.energy_batch(n_qubits, reference, [hamiltonian for *_, hamiltonian in registers])
    # Runtime reports no standard error (NaN) for a linearly extrapolated energy; the energy itself must be finite.
    if not all(math.isfinite(energy) for energy, _std in energies):
        raise ValueError(f"non-finite energies: {energies}")
    return energies


def local_arms():
    """The PAW calculations and the simulator curves; the exact one must reproduce Mandacaru's own energy."""
    atoms = [calculator(distance) for distance in DISTANCES]
    for a in atoms:
        a.get_potential_energy()
    reference = [a.calc.result.energy_hartree for a in atoms]
    registers = [register(a) for a in atoms]
    exact = measure(atoms[0].calc.provider, registers)
    for distance, own, (energy, _) in zip(DISTANCES, reference, exact):
        assert math.isclose(energy, own, rel_tol=0, abs_tol=1e-8), \
            f"{distance} A: Estimator {energy} against Mandacaru {own}"
    # The sampled arm is Mandacaru's own noiseless run at the same shots: its standard error is the
    # quadrature one, like Runtime's (the local Estimator's `stds` is a linear, upper-bound sum).
    sampled = [calculator(distance, "AER_simulator") for distance in DISTANCES]
    for a in sampled:
        a.get_potential_energy()
    write(LOCAL, [{"distance_A": d, "exact_Ha": e[0], "sampled_Ha": s.calc.result.energy_hartree,
                   "sampled_std_Ha": s.calc.result.energy_error, "terms": len(h.terms),
                   "bases": len(atoms[0].calc.context.qwc_groups(list(h.terms)))}
                  for d, e, s, (*_, h) in zip(DISTANCES, exact, sampled, registers)])


def submit(level, cap):
    """One Estimator job of all six distances at ``level``, with Runtime's ``max_execution_time`` at ``cap``.

    Refuses by name, before anything is queued: a level already recorded (in any file), level 2 without
    level 1, no ``cap`` (Runtime gives no usage estimate before a job exists, see the module docstring),
    a cap above ``JOB_LIMIT`` and a quota under ``QUOTA_FLOOR``.  The record goes to a file of its own,
    created here."""
    saved = records()
    if f"level{level}" in saved:
        raise SystemExit(f"level {level} is already recorded: paid data is never overwritten")
    if level == 2 and "level1" not in saved:
        raise SystemExit("submit level 1 first: level 2 follows a level 1 job that was read back")
    if cap is None:
        raise SystemExit("--cap SECONDS is required, nothing is submitted: Runtime gives no usage estimate "
                         "before a job exists (job.usage_estimation reads a submitted job, and it overran "
                         "the bill 4.4 to 5.5 times on these jobs), so the per-job limit is the "
                         "max_execution_time that Runtime itself enforces, which is the cap you pass")
    if cap > JOB_LIMIT:
        raise SystemExit(f"the cap is {cap} s, above the {JOB_LIMIT} s limit per job: nothing submitted")
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()
    before = service.usage()["usage_remaining_seconds"]
    if before < QUOTA_FLOOR:
        raise SystemExit(f"{before} s of quota remain, under the {QUOTA_FLOOR} s floor: nothing submitted")
    atoms = [calculator(distance) for distance in DISTANCES]
    for a in atoms:
        a.get_potential_energy()
    registers = [register(a) for a in atoms]
    options = {**LEVELS[level], "max_execution_time": cap}
    hardware = calculator(DISTANCES[0], BACKEND, {"physical_qubits": QUBITS, "run_budget": {"jobs": 1},
                                                  "estimator_options": options})
    provider = hardware.calc.provider
    failure, energies = None, []
    try:
        energies = measure(provider, registers)
    except Exception as error:  # the job already paid for is recorded before this is raised
        failure = f"{type(error).__name__}: {error}"
        if provider.last_result is not None:     # keep what came back, even when it was refused
            energies = [(float(pub.data.evs), float(pub.data.stds)) for pub in provider.last_result]
    if not provider.run_jobs:
        raise SystemExit(f"nothing was queued: {failure}")
    job = provider.run_jobs[-1]
    after = service.usage()["usage_remaining_seconds"]
    metadata = [dict(pub.metadata) for pub in provider.last_result] if provider.last_result else []
    record = {
        "job_id": job.job_id(), "backend": BACKEND, "physical_qubits": QUBITS, "shots_per_basis": SHOTS,
        "estimator_options": options, "failure": failure,
        "usage_estimation_s": job.usage_estimation["quantum_seconds"],
        "metrics": job.metrics(), "quota_before_s": before, "quota_after_s": after,
        "pubs": [{"distance_A": d, "energy_Ha": e, "std_Ha": s, "metadata": m}
                 for d, (e, s), m in zip(DISTANCES, energies, metadata or [{}] * len(DISTANCES))]}
    with open(level_path(level), "x") as handle:    # this level's own file: no other record is opened
        json.dump({f"level{level}": record}, handle, indent=2, default=str)
    if failure is not None:
        raise SystemExit(failure)


def report(out=DATA):
    """The four curves: read, never submitted.  The CSV and the plot go to ``out``, each only when it is not there."""
    local, saved = read(LOCAL), records()
    rows = []
    for index, row in enumerate(local):
        entry = {"distance_A": row["distance_A"], "exact_Ha": row["exact_Ha"], "sampled_Ha": row["sampled_Ha"],
                 "sampled_std_Ha": row["sampled_std_Ha"]}
        for level in (1, 2):
            pub = saved.get(f"level{level}", {}).get("pubs", [{}] * len(local))[index]
            entry[f"ibm_level{level}_Ha"] = pub.get("energy_Ha", "")
            entry[f"ibm_level{level}_std_Ha"] = pub.get("std_Ha", "")
        rows.append(entry)
    table, plot = os.path.join(out, TABLE), os.path.join(out, PLOT)
    for path in (table, plot):
        if os.path.exists(path):
            print(f"{path} exists: not rewritten (pass --out DIR to write it elsewhere)")
    if not os.path.exists(table):
        write(table, rows)
    x = [float(r["distance_A"]) for r in rows]
    plt.figure(figsize=(7, 4.5))
    plt.plot(x, [float(r["exact_Ha"]) for r in rows], "k-", label="simulator, exact")
    plt.errorbar(x, [float(r["sampled_Ha"]) for r in rows], [float(r["sampled_std_Ha"]) for r in rows],
                 fmt="s", capsize=3, label=f"simulator, sampled ({SHOTS} shots)")
    for level in (1,):    # level 2 stays in the CSV and the table, not in the plot
        shown = [r for r in rows if r[f"ibm_level{level}_Ha"] != ""]
        if shown:
            plt.errorbar([float(r["distance_A"]) for r in shown], [float(r[f"ibm_level{level}_Ha"]) for r in shown],
                         [float(r[f"ibm_level{level}_std_Ha"]) for r in shown]    # no bars where Runtime gives NaN
                         if all(math.isfinite(float(r[f"ibm_level{level}_std_Ha"])) for r in shown) else None,
                         fmt="o", capsize=3,
                         label=f"{BACKEND}, resilience {level} (job {saved[f'level{level}']['job_id'][:8]})")
    plt.xlabel("Li-H distance (Angstrom)")
    plt.ylabel("Energy of the Hartree-Fock determinant (Ha)")
    plt.title("LiH, PAW-LCAO DZP, 2 electrons in 3 orbitals (6 qubits)")
    plt.legend()
    plt.tight_layout()
    if not os.path.exists(plot):
        plt.savefig(plot, dpi=150)
    print(f"{'d (A)':>6s} {'exact':>9s} {'sampled':>17s} {'level 1':>17s} {'level 2':>17s}   (Ha, +- one standard error)")
    for r in rows:
        cells = [f"{float(r[key + '_Ha']):9.5f} +-{float(r[key + '_std_Ha']):6.4f}".replace("nan", " n/a")
                 if r[key + "_Ha"] != "" else " " * 17
                 for key in ("sampled", "ibm_level1", "ibm_level2")]
        print(f"{float(r['distance_A']):6.2f} {float(r['exact_Ha']):9.5f} {cells[0]} {cells[1]} {cells[2]}")


if __name__ == "__main__":
    if "--local" in sys.argv:
        local_arms()
    elif "--submit" in sys.argv:
        submit(int(sys.argv[sys.argv.index("--submit") + 1]),
               int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else None)
    else:
        report(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else DATA)
