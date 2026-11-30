"""LiH with VASQA under two annealing schedules, at equal steps and equal seed.

Both chains run from 0.1 eV to 1 meV over the same number of proposals.  The
geometric schedule cools by the same factor at every step; the logarithmic one
cools early and then crawls near the final temperature.  The temperature of each
proposal is read back from the chain's own records.
"""
import os
from ase.build import molecule
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

STEPS = 60
SHOWN = (0, 10, 30, STEPS - 1)

lines = []
for schedule in ("geometric", "logarithmic"):
    atoms = molecule("LiH")
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="vasqa",
                           basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.25,
                           pool="qeb",
                           max_steps=STEPS,
                           temperature={"initial": 0.1, "final": 1e-3,
                                        "schedule": schedule},
                           seed=7,
                           txt=os.path.join(DATA, f"lih_{schedule}.log"))
    atoms.get_potential_energy()
    result = atoms.calc.result

    lines.append(f"{schedule}:")
    for k in SHOWN:
        lines.append(f"  step {k:3d}   T = {result.steps[k].temperature:.3e} eV")
    lines.append(f"  best energy {result.best_energy:.6f} eV "
                 f"({len(result.best_energy_operators)} operators)")
    lines.append(f"  lowest cost {result.optimal_cost:.6f} eV")

report = "\n".join(lines)
print(report)
with open(os.path.join(DATA, "lih_schedules.txt"), "w") as handle:
    handle.write(report + "\n")
