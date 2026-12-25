"""GPU vs CPU analysis in Mandacaru (CUDA on Linux / Metal on macOS).

Compares `resources={"device": True}` against `resources={"device": False}` on:
1. A periodic crystal DFT calculation (`precision="float32"`).
2. A variational quantum calculation (`adapt-vqe`, `precision="float32"`).
3. A `precision="float64"` reference run showing why FP64 remains on CPU on consumer GPUs.

All outputs are written to `examples/gpu/data/`.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def timed_run(label: str, atoms: Atoms, **kwargs) -> dict:
    start = time.perf_counter()
    calc = Mandacaru(**kwargs)
    atoms_copy = atoms.copy()
    atoms_copy.calc = calc
    energy = float(atoms_copy.get_potential_energy())
    elapsed = time.perf_counter() - start
    peaks = calc.context.peaks()
    calc.close()
    return {
        "label": label,
        "method": kwargs["method"],
        "precision": kwargs.get("precision", "float64"),
        "device_requested": kwargs.get("resources", {}).get("device", True),
        "energy_ev": energy,
        "wall_seconds": round(elapsed, 4),
        "device_report": peaks["device"],
        "peak_mib": round(float(peaks["context_peak_MiB"]), 2),
    }


si = bulk("Si", "diamond", a=5.43)
lih = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
lih.center(vacuum=3.5)

rows = [
    timed_run(
        "Si_DFT_f32_GPU", si, method="dft", xc="pbe", precision="float32",
        basis={"name": "PAW-LCAO", "size": "SZ"}, kpts={"size": (2, 2, 2), "gamma": True},
        grid_spacing=0.25, resources={"device": True}, txt=str(DATA_DIR / "si_dft_f32_gpu.log"),
    ),
    timed_run(
        "Si_DFT_f32_CPU", si, method="dft", xc="pbe", precision="float32",
        basis={"name": "PAW-LCAO", "size": "SZ"}, kpts={"size": (2, 2, 2), "gamma": True},
        grid_spacing=0.25, resources={"device": False}, txt=str(DATA_DIR / "si_dft_f32_cpu.log"),
    ),
    timed_run(
        "Si_DFT_f64_CPU", si, method="dft", xc="pbe", precision="float64",
        basis={"name": "PAW-LCAO", "size": "SZ"}, kpts={"size": (2, 2, 2), "gamma": True},
        grid_spacing=0.25, resources={"device": True}, txt=str(DATA_DIR / "si_dft_f64.log"),
    ),
    timed_run(
        "LiH_ADAPT_VQE_f32_GPU", lih, method="adapt-vqe", precision="float32",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        active_space={"frozen": "auto", "orbitals": 2},
        resources={"device": True}, txt=str(DATA_DIR / "lih_adapt_f32_gpu.log"),
    ),
    timed_run(
        "LiH_ADAPT_VQE_f32_CPU", lih, method="adapt-vqe", precision="float32",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        active_space={"frozen": "auto", "orbitals": 2},
        resources={"device": False}, txt=str(DATA_DIR / "lih_adapt_f32_cpu.log"),
    ),
]

json_path = DATA_DIR / "gpu_vs_cpu_summary.json"
json_path.write_text(json.dumps(rows, indent=2) + "\n")

csv_path = DATA_DIR / "gpu_vs_cpu_summary.csv"
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"{'Case':<24} {'Precision':<8} {'Energy (eV)':>14} {'Time (s)':>10}  Device")
print("-" * 100)
for row in rows:
    print(
        f"{row['label']:<24} {row['precision']:<8} {row['energy_ev']:>14.6f} "
        f"{row['wall_seconds']:>10.4f}  {row['device_report']}"
    )
print(f"\nSaved summary to {csv_path} and {json_path}")
