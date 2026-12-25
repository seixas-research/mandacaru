"""Periodic crystal DFT (PAW-LCAO and NAO-AE) with GPU acceleration.

Runs bulk diamond silicon in `precision="float32"` with `resources={"device": True}` vs
`resources={"device": False}`, checking total energy, atomic forces, and device telemetry.
Large grids and basis sets automatically dispatch matrix products, Gram tiles, and 3D FFTs
to CUDA (Linux) or Metal (macOS) once above the hardware break-even thresholds.

Outputs are saved under `examples/gpu/data/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from ase.build import bulk

from mandacaru import Mandacaru

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def run_crystal(name: str, basis: dict, extra: dict) -> dict:
    si = bulk("Si", "diamond", a=5.43)
    si.positions[1, 0] += 0.04  # nonzero forces for GPU/CPU verification

    out = {}
    for use_gpu in (True, False):
        tag = "gpu" if use_gpu else "cpu"
        t0 = time.perf_counter()
        atoms = si.copy()
        atoms.calc = Mandacaru(
            method="dft",
            xc="pbe",
            precision="float32",
            basis=basis,
            kpts={"size": (2, 2, 2), "gamma": True},
            resources={"device": use_gpu},
            txt=str(DATA_DIR / f"si_{name}_{tag}.log"),
            **extra,
        )
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        elapsed = time.perf_counter() - t0
        out[tag] = {
            "energy_ev": energy,
            "max_force_ev_a": float(np.max(np.abs(forces))),
            "wall_seconds": round(elapsed, 4),
            "device_report": atoms.calc.context.peaks()["device"],
            "forces": forces.tolist(),
        }
        atoms.calc.close()
    f_diff = float(np.max(np.abs(np.asarray(out["gpu"]["forces"]) - np.asarray(out["cpu"]["forces"]))))
    out["energy_diff_ev"] = abs(out["gpu"]["energy_ev"] - out["cpu"]["energy_ev"])
    out["max_force_diff_ev_a"] = f_diff
    print(
        f"{name:<10} GPU={out['gpu']['energy_ev']:.6f} eV ({out['gpu']['wall_seconds']:.3f}s) | "
        f"CPU={out['cpu']['energy_ev']:.6f} eV ({out['cpu']['wall_seconds']:.3f}s) | "
        f"|dE|={out['energy_diff_ev']:.2e} eV | max|dF|={f_diff:.2e} eV/A"
    )
    print(f"           device: {out['gpu']['device_report']}")
    return out


report = {
    "paw_lcao": run_crystal("paw_lcao", {"name": "PAW-LCAO", "size": "SZ"}, {"grid_spacing": 0.25}),
    "nao_ae": run_crystal("nao_ae", {"name": "NAO-AE", "size": "SZ", "integration_level": 1}, {}),
}
out_path = DATA_DIR / "periodic_dft_gpu.json"
out_path.write_text(json.dumps(report, indent=2) + "\n")
print(f"\nSaved results to {out_path}")
