"""LiH basis-set and ADAPT-VQE operator-pool comparison across bond lengths.

Computes LiH total energies for STO-3G and 3-21G across four operator pools
(fermionic, qubit, qeb, ceo), reusing the same cached Hamiltonian for every
pool at each geometry, and saves CSV + comparison plot under ``data/``.
"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.integrals import Grid
from mandacaru.units import BOHR_TO_ANGSTROM

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

BASES = ("STO-3G", "3-21G")
POOLS = ("fermionic", "qubit", "qeb", "ceo")
FIELDS = (
    "basis", "pool", "distance_A", "energy_eV", "reference_eV",
    "num_operators", "converged", "inner_failures", "n_qubits", "particle_sector_weight",
)

spacing = 0.12
half_width = 4.8
points = 8
max_iterations = 40

grid = Grid(center=[0.0, 0.0, 0.0], box_size=half_width, grid_spacing=spacing)
actual_spacing = float(grid.dz * BOHR_TO_ANGSTROM)
distances = 1.12 + 2 * actual_spacing * np.arange(points)

rows = []
csv_path = DATA / "lih_basis_pool_scan.csv"
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    with tempfile.TemporaryDirectory(prefix="mandacaru-lih-") as directory:
        for basis in BASES:
            for index, distance in enumerate(distances):
                atoms = Atoms(
                    "LiH",
                    positions=[[0, 0, -distance / 2], [0, 0, distance / 2]],
                    pbc=False,
                )
                cache = str(Path(directory) / f"{basis}-{index}.json")
                for pool in POOLS:
                    settings = dict(
                        method="adapt-vqe",
                        pool=pool,
                        optimizer={"method": "L-BFGS", "maxiter": 1000, "tol": 1e-12},
                        gradient="analytic",
                        convergence={"gradient": 1e-5},
                        max_iterations=max_iterations,
                        sparse=True,
                        sector=(pool != "qubit"),
                        execute_circuits=False,
                        profile=False,
                    )
                    if pool == POOLS[0]:
                        calc = Mandacaru(
                            **settings,
                            basis=basis,
                            grid=grid,
                            active_space={"frozen": "auto"},
                            mapping="jordan_wigner",
                            save_hamiltonian=cache,
                            hamiltonian_format="json",
                        )
                        atoms.calc = calc
                        atoms.get_potential_energy()
                        result = calc.result
                    else:
                        calc = Mandacaru(**settings, load_hamiltonian=cache)
                        result = calc.run()

                    state = result.state()
                    half = calc.n_qubits // 2
                    basis_states = np.arange(state.size, dtype=np.uint64)
                    in_sector = (
                        (np.bitwise_count(basis_states >> np.uint64(half)) == 1)
                        & (np.bitwise_count(basis_states & np.uint64((1 << half) - 1)) == 1)
                    )
                    row = dict(
                        basis=basis,
                        pool=pool,
                        distance_A=float(distance),
                        energy_eV=result.optimal_energy,
                        reference_eV=result.reference_energy,
                        num_operators=result.num_operators,
                        converged=result.converged,
                        inner_failures=len(result.optimizer_failures),
                        n_qubits=calc.n_qubits,
                        particle_sector_weight=float(np.sum(np.abs(state[in_sector]) ** 2)),
                    )
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()
                    print(
                        f"{basis:8s} {pool:10s} R={distance:.3f} A "
                        f"E={result.optimal_energy:.6f} eV converged={result.converged}",
                        flush=True,
                    )

colors = ("#0072B2", "#D55E00", "#009E73", "#882255")
markers = ("o", "s", "^", "D")
fig, axes = plt.subplots(2, len(BASES), figsize=(10.5, 7.2), sharex=True, layout="constrained")
for column, basis in enumerate(BASES):
    ref_rows = [r for r in rows if r["basis"] == basis and r["pool"] == "fermionic"]
    reference = np.array([r["energy_eV"] for r in ref_rows])
    for pool, color, marker in zip(POOLS, colors, markers):
        series = [r for r in rows if r["basis"] == basis and r["pool"] == pool]
        dists = np.array([r["distance_A"] for r in series])
        energies = np.array([r["energy_eV"] for r in series])
        good = np.array([r["converged"] and r["inner_failures"] == 0 for r in series])
        for ax, values in ((axes[0, column], energies), (axes[1, column], 1000 * (energies - reference))):
            ax.plot(dists, values, color=color, marker=marker, markersize=6,
                    markerfacecolor="none", linewidth=1.2, label=pool)
            if not good.all():
                ax.scatter(dists[~good], values[~good], color="black", marker="x", s=65, zorder=10)
    axes[0, column].set_title(f"Mandacaru {basis} · {ref_rows[0]['n_qubits']} qubits")
    axes[0, column].set_ylabel("Total energy (eV)")
    axes[0, column].ticklabel_format(useOffset=False, axis="y")
    axes[0, column].legend(frameon=False, fontsize=9)
    axes[1, column].axhline(0, color="0.6", linewidth=0.8)
    axes[1, column].set_ylabel("Difference from fermionic pool (meV)")
    axes[1, column].set_xlabel("Li-H distance (A)")

for ax in axes.flat:
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle("LiH: basis sets and ADAPT-VQE operator pools", fontsize=13)
png_path = DATA / "lih_basis_pool_scan.png"
fig.savefig(png_path, dpi=180, facecolor="white")
plt.close(fig)
print(f"Saved {csv_path} and {png_path}")
