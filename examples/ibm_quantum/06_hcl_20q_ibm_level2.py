"""HCl in a 20-qubit active space on an IBM Quantum processor, resilience level 2.

Modes:
    python 06_hcl_20q_ibm_level2.py                      read saved data, print table, plot (never submits)
    python 06_hcl_20q_ibm_level2.py --out DIR            same, writing the plot into DIR
    python 06_hcl_20q_ibm_level2.py --local              run local statevector and sampled reference arms
    python 06_hcl_20q_ibm_level2.py --submit --cap SEC   submit to hardware (refuses if paid data exists)

The files in ``data/`` are paid hardware results and are never overwritten.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TABLE = os.path.join(DATA, "hcl_20q_ibm_level2_zne_linear.csv")
JOB = os.path.join(DATA, "hcl_20q_ibm_level2_zne_linear_job.json")
LOCAL = os.path.join(DATA, "hcl_20q_local.csv")
HF = os.path.join(DATA, "hcl_20q_hf_compare.csv")
PLOT = "hcl_20q_hf_compare.png"
PAID = [os.path.join(DATA, name) for name in (
    "hcl_20q_ibm_level2_job.json", "hcl_20q_ibm_level2_linear_job.json", "hcl_20q_hf_compare.csv",
    os.path.basename(JOB), os.path.basename(TABLE))]

BACKEND = "ibm_kingston"
QUBITS = [117, 105, 106, 107, 108, 109, 110, 111, 98, 91, 90, 89, 78, 69, 68, 67, 57, 47, 46, 45]
SHOTS = 16
JOBS = 2
JOB_LIMIT = 100
QUOTA_FLOOR = 374


def estimator_options(cap):
    return {"resilience_level": 2, "max_execution_time": cap,
            "resilience": {"zne": {"noise_factors": (1, 3), "extrapolator": "linear"}}}


def calculator(device="AER_simulator", shots=0, cap=None, **extra):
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
        options["backend_options"] = (
            {"physical_qubits": QUBITS, "run_budget": {"jobs": JOBS},
             "estimator_options": estimator_options(cap)}
            if device == BACKEND else {"max_bases_per_job": 20})
    options.update(extra)
    atoms.calc = Mandacaru(**options)
    return atoms


def row(arm, atoms, exact_at_angles=""):
    result = atoms.calc.result
    angles = [str(angle) for angle in result.optimal_parameters]
    return {"arm": arm, "energy_Ha": result.energy_hartree, "std_Ha": result.energy_error or "",
            "exact_at_angles_Ha": exact_at_angles,
            "angles": " ".join(angles) if len(angles) < 4 else f"{len(angles)} angles",
            "evaluations": result.num_evaluations}


def exact_at(exact, atoms):
    angles = [float(angle) for angle in atoms.calc.result.optimal_parameters]
    return exact.calc.problem.evaluate(angles, indices=exact.calc.result._raw["indices"],
                                       trotter=True)["energy_ha"]


def write_new(path, rows):
    with open(path, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--cap", type=int, default=None)
    parser.add_argument("--out", default=DATA)
    args = parser.parse_args()

    if args.local:
        converged = calculator(max_iterations=300, pool="fermionic",
                               convergence={"gradient": 1e-4, "energy": None})
        converged.get_potential_energy()
        exact = calculator()
        exact.get_potential_energy()
        sampled = calculator("AER_simulator", SHOTS)
        sampled.get_potential_energy()
        write_new(LOCAL, [row("converged ADAPT (reference)", converged), row("exact, one operator", exact),
                          row("sampled, noiseless", sampled, exact_at(exact, sampled))])
    elif args.submit:
        present = [path for path in PAID if os.path.exists(path)]
        if present:
            raise SystemExit("paid hardware data exists, nothing is submitted: "
                             + ", ".join(os.path.basename(path) for path in present))
        if args.cap is None:
            raise SystemExit("--cap SECONDS is required, nothing is submitted")
        if args.cap > JOB_LIMIT:
            raise SystemExit(f"the cap is {args.cap} s, above the {JOB_LIMIT} s limit per job: nothing submitted")
        if not os.path.exists(LOCAL):
            raise SystemExit("run --local first: the table compares the processor with its references")
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()
        before = service.usage()["usage_remaining_seconds"]
        if before < QUOTA_FLOOR:
            raise SystemExit(f"{before} s of quota remain, under the {QUOTA_FLOOR} s floor: nothing submitted")
        exact = calculator()
        exact.get_potential_energy()
        atoms = calculator(BACKEND, SHOTS, args.cap)
        provider = atoms.calc.provider
        failure = None
        try:
            atoms.get_potential_energy()
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        after = service.usage()["usage_remaining_seconds"]
        with open(JOB, "x") as handle:
            json.dump({"backend": BACKEND, "physical_qubits": QUBITS, "shots_per_basis": SHOTS,
                       "estimator_options": estimator_options(args.cap),
                       "failure": failure, "run_usage": provider.run_usage(), "quota_before_s": before,
                       "quota_after_s": after,
                       "jobs": [{"job_id": job.job_id(), "usage_estimation": job.usage_estimation,
                                 "metrics": job.metrics()}
                                for job in provider.run_jobs]}, handle, indent=2, default=str)
        if failure is not None:
            raise SystemExit(failure)
        write_new(TABLE, [*read(LOCAL), row(f"{BACKEND}, level 2", atoms, exact_at(exact, atoms))])
    else:
        rows = read(HF)
        print(f"{'arm':56s} {'E (Ha)':>11s} {'std (Ha)':>9s} {'error (mHa)':>12s}")
        measured = [r for r in rows if r["energy_Ha"]]
        for r in rows:
            if r["energy_Ha"]:
                std = f"{float(r['std_Ha']):9.4f}" if r["std_Ha"] else " " * 9
                print(f"{r['arm']:56s} {float(r['energy_Ha']):11.6f} {std} {float(r['error_vs_exact_mHa']):12.2f}")
            else:
                print(f"{r['arm']:56s} {r['note']}")
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, PLOT)
        if os.path.exists(path):
            print(f"{path} exists: the plot was not rewritten (pass --out DIR to write it elsewhere)")
        else:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.errorbar(
                [float(r["energy_Ha"]) for r in measured],
                [f"{r['arm'][:34]} {r['job_id'][:7]}" for r in measured],
                xerr=[float(r["std_Ha"]) if r["std_Ha"] else 0.0 for r in measured],
                fmt="o", capsize=3,
            )
            ax.axvline(float(rows[0]["energy_Ha"]), color="k", lw=0.8,
                       label="exact Hartree-Fock energy of the active space")
            ax.set_xlabel("energy of the Hartree-Fock determinant (Ha)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
