"""LiH dissociation curve on an IBM Quantum processor: simulator, resilience level 1, level 2.

Modes:
    python 07_lih_dissociation_res12.py                      read saved data, write CSV & plot
    python 07_lih_dissociation_res12.py --out DIR            same, writing CSV & plot into DIR
    python 07_lih_dissociation_res12.py --local              run local PAW & simulator curves
    python 07_lih_dissociation_res12.py --submit 1 --cap SEC submit level 1 job (refuses if recorded)
    python 07_lih_dissociation_res12.py --submit 2 --cap SEC submit level 2 job (needs level 1)

Job records in ``data/`` are paid hardware data and are never overwritten.
"""
import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase import Atoms
from mandacaru import Mandacaru
from mandacaru.core import PauliSum

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STEM = os.path.join(DATA, "lih_paw_dzp_res12")
LOCAL, JOBS = STEM + "_local.csv", STEM + "_jobs.json"
TABLE, PLOT = "lih_paw_dzp_res12.csv", "lih_paw_dzp_res12.png"

DISTANCES = (1.2, 1.4, 1.6, 2.0, 2.5, 3.0)
SHOTS = 256
BACKEND = "ibm_kingston"
QUBITS = [117, 105, 106, 107, 108, 109]
LEVELS = {
    1: {"resilience_level": 1},
    2: {"resilience_level": 2, "resilience": {"zne": {"noise_factors": (1, 3), "extrapolator": "linear"}}},
}
JOB_LIMIT = 50
QUOTA_FLOOR = 224


def level_path(level):
    return f"{STEM}_level{level}_job.json"


def records():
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
    problem = atoms.calc.problem
    return (problem.num_qubits, list(problem.reference_qubits),
            PauliSum({label: complex(re, im) for label, re, im in problem.hamiltonian_terms},
                     num_qubits=problem.num_qubits))


def write(path, rows):
    with open(path, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(provider, registers):
    n_qubits, reference, _ = registers[0]
    energies = provider.energy_batch(n_qubits, reference, [hamiltonian for *_, hamiltonian in registers])
    if not all(math.isfinite(energy) for energy, _std in energies):
        raise ValueError(f"non-finite energies: {energies}")
    return energies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--submit", type=int, choices=(1, 2), default=None)
    parser.add_argument("--cap", type=int, default=None)
    parser.add_argument("--out", default=DATA)
    args = parser.parse_args()

    if args.local:
        atoms = [calculator(distance) for distance in DISTANCES]
        for a in atoms:
            a.get_potential_energy()
        reference = [a.calc.result.energy_hartree for a in atoms]
        registers = [register(a) for a in atoms]
        exact = measure(atoms[0].calc.provider, registers)
        for distance, own, (energy, _) in zip(DISTANCES, reference, exact):
            assert math.isclose(energy, own, rel_tol=0, abs_tol=1e-8), \
                f"{distance} A: Estimator {energy} against Mandacaru {own}"
        sampled = [calculator(distance, "AER_simulator") for distance in DISTANCES]
        for a in sampled:
            a.get_potential_energy()
        write(LOCAL, [{"distance_A": d, "exact_Ha": e[0], "sampled_Ha": s.calc.result.energy_hartree,
                       "sampled_std_Ha": s.calc.result.energy_error, "terms": len(h.terms),
                       "bases": len(atoms[0].calc.context.qwc_groups(list(h.terms)))}
                      for d, e, s, (*_, h) in zip(DISTANCES, exact, sampled, registers)])
    elif args.submit is not None:
        level = args.submit
        saved = records()
        if f"level{level}" in saved:
            raise SystemExit(f"level {level} is already recorded: paid data is never overwritten")
        if level == 2 and "level1" not in saved:
            raise SystemExit("submit level 1 first: level 2 follows a level 1 job that was read back")
        if args.cap is None:
            raise SystemExit("--cap SECONDS is required, nothing is submitted")
        if args.cap > JOB_LIMIT:
            raise SystemExit(f"the cap is {args.cap} s, above the {JOB_LIMIT} s limit per job: nothing submitted")
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()
        before = service.usage()["usage_remaining_seconds"]
        if before < QUOTA_FLOOR:
            raise SystemExit(f"{before} s of quota remain, under the {QUOTA_FLOOR} s floor: nothing submitted")
        atoms = [calculator(distance) for distance in DISTANCES]
        for a in atoms:
            a.get_potential_energy()
        registers = [register(a) for a in atoms]
        options = {**LEVELS[level], "max_execution_time": args.cap}
        hardware = calculator(DISTANCES[0], BACKEND, {"physical_qubits": QUBITS, "run_budget": {"jobs": 1},
                                                      "estimator_options": options})
        provider = hardware.calc.provider
        failure, energies = None, []
        try:
            energies = measure(provider, registers)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            if provider.last_result is not None:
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
        with open(level_path(level), "x") as handle:
            json.dump({f"level{level}": record}, handle, indent=2, default=str)
        if failure is not None:
            raise SystemExit(failure)
    else:
        with open(LOCAL, newline="") as handle:
            local = list(csv.DictReader(handle))
        saved = records()
        rows = []
        for index, r in enumerate(local):
            entry = {"distance_A": r["distance_A"], "exact_Ha": r["exact_Ha"],
                     "sampled_Ha": r["sampled_Ha"], "sampled_std_Ha": r["sampled_std_Ha"]}
            for level in (1, 2):
                pub = saved.get(f"level{level}", {}).get("pubs", [{}] * len(local))[index]
                entry[f"ibm_level{level}_Ha"] = pub.get("energy_Ha", "")
                entry[f"ibm_level{level}_std_Ha"] = pub.get("std_Ha", "")
            rows.append(entry)
        os.makedirs(args.out, exist_ok=True)
        table, plot = os.path.join(args.out, TABLE), os.path.join(args.out, PLOT)
        for path in (table, plot):
            if os.path.exists(path):
                print(f"{path} exists: not rewritten (pass --out DIR to write it elsewhere)")
        if not os.path.exists(table):
            write(table, rows)
        if not os.path.exists(plot):
            x = [float(r["distance_A"]) for r in rows]
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(x, [float(r["exact_Ha"]) for r in rows], "k-", label="simulator, exact")
            ax.errorbar(x, [float(r["sampled_Ha"]) for r in rows], [float(r["sampled_std_Ha"]) for r in rows],
                        fmt="s", capsize=3, label=f"simulator, sampled ({SHOTS} shots)")
            shown = [r for r in rows if r["ibm_level1_Ha"] != ""]
            if shown:
                ax.errorbar(
                    [float(r["distance_A"]) for r in shown],
                    [float(r["ibm_level1_Ha"]) for r in shown],
                    [float(r["ibm_level1_std_Ha"]) for r in shown],
                    fmt="o", capsize=3,
                    label=f"{BACKEND}, resilience 1 (job {saved['level1']['job_id'][:8]})",
                )
            ax.set_xlabel("Li-H distance (Angstrom)")
            ax.set_ylabel("Energy of the Hartree-Fock determinant (Ha)")
            ax.set_title("LiH, PAW-LCAO DZP, 2 electrons in 3 orbitals (6 qubits)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(plot, dpi=150)
            plt.close(fig)
        print(f"{'d (A)':>6s} {'exact':>9s} {'sampled':>17s} {'level 1':>17s} {'level 2':>17s}   (Ha, +- one standard error)")
        for r in rows:
            cells = [f"{float(r[key + '_Ha']):9.5f} +-{float(r[key + '_std_Ha']):6.4f}".replace("nan", " n/a")
                     if r[key + "_Ha"] != "" else " " * 17
                     for key in ("sampled", "ibm_level1", "ibm_level2")]
            print(f"{float(r['distance_A']):6.2f} {float(r['exact_Ha']):9.5f} {cells[0]} {cells[1]} {cells[2]}")
