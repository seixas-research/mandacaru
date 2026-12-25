"""Variational quantum simulation (VQE and ADAPT-VQE) with GPU acceleration.

Runs LiH in the NAO-AE basis using `precision="float32"` with GPU routing enabled
(`resources={"device": True}`) and disabled (`resources={"device": False}`), verifying
energy agreement and reporting the `[PERFORMANCE]` device kernel counts.

Outputs are saved under `examples/gpu/data/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ase import Atoms

from mandacaru import Mandacaru

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

lih = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
lih.center(vacuum=3.5)

summary = {}
for method in ("vqe", "adapt-vqe"):
    results = {}
    for use_gpu in (True, False):
        tag = "gpu" if use_gpu else "cpu"
        t0 = time.perf_counter()
        calc = Mandacaru(
            method=method,
            basis={"name": "NAO-AE", "size": "DZP", "integration_level": 1},
            active_space={"frozen": "auto", "orbitals": 3},
            precision="float32",
            resources={"device": use_gpu},
            txt=str(DATA_DIR / f"lih_{method}_{tag}.log"),
        )
        res = calc.run(lih)
        elapsed = time.perf_counter() - t0
        results[tag] = {
            "energy_ev": float(res.optimal_energy),
            "wall_seconds": round(elapsed, 4),
            "device_report": calc.context.peaks()["device"],
        }
        calc.close()
    diff = abs(results["gpu"]["energy_ev"] - results["cpu"]["energy_ev"])
    results["energy_diff_ev"] = diff
    summary[method] = results
    print(
        f"{method:<10} GPU={results['gpu']['energy_ev']:.6f} eV ({results['gpu']['wall_seconds']:.3f}s) | "
        f"CPU={results['cpu']['energy_ev']:.6f} eV ({results['cpu']['wall_seconds']:.3f}s) | "
        f"|dE|={diff:.2e} eV"
    )
    print(f"           device: {results['gpu']['device_report']}")

out_path = DATA_DIR / "quantum_vqe_gpu.json"
out_path.write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nSaved results to {out_path}")
