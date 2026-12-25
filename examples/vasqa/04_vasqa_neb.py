"""Collinear proton transfer in H3+ with a climbing-image NEB over VASQA energies and forces.

Three protons sit on a line in an 8 Angstrom cell with the two end protons fixed at z = 2.0
and 6.0 Angstrom ([H-H...H]+ -> [H...H-H]+). Five interior images are unevenly spaced and
offset 0.20 Angstrom in x so ASE's climbing-image NEB exercises both the optimizer and ansatz
transfer. Runs both starting recipes:

  empty  every image starts from the empty sequence (transfer=True alone);
  chain  transfer_from seeds image i from image i - 1 (reactant seeds image 1).
"""
import os
from ase import Atoms
from ase.constraints import FixAtoms
from ase.mep import NEB
from ase.optimize import BFGS
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

MIDDLE = [
    (4.0, 4.0, 3.1667),
    (4.2, 4.0, 3.3334),
    (4.2, 4.0, 3.5834),
    (4.2, 4.0, 3.75),
    (4.2, 4.0, 4.1667),
    (4.2, 4.0, 4.5834),
    (4.0, 4.0, 4.8333),
]
INTERIOR = len(MIDDLE) - 2
SEEDS = {"reactant": 501, "product": 511, "images": [521, 522, 523, 524, 525]}
FMAX, STEPS, MAXSTEP, SPRING = 0.1, 40, 0.1, 0.1

BASE = dict(
    method="vasqa",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    grid_spacing=0.25,
    pool="qeb",
    charge=1,
    project_translation=True,
    max_steps=30,
    max_length=20,
    optimizer={"method": "SLSQP", "maxiter": 2000, "tol": 1e-12},
    proposal="gradient",
    proposal_temperature=0.1,
    position_temperature=0.5,
    temperature={"initial": 0.1, "final": 0.001},
)
TRANSFER = dict(
    transfer=True,
    transfer_threshold=0.9,
    transfer_steps=6,
    transfer_temperature={"initial": 5e-3, "final": 1e-3},
)


def refused(record):
    """True when a transfer attempt was refused (overlap under threshold or rejected relaxation)."""
    return (not record["accepted"]) and record.get("confidence", 0.0) > 0.0


barriers = {}
for recipe in ("empty", "chain"):
    path = os.path.join(DATA, f"h3p_{recipe}")
    images = []
    for middle in MIDDLE:
        atoms = Atoms("H3", positions=[[4.0, 4.0, 2.0], list(middle), [4.0, 4.0, 6.0]], cell=[8.0] * 3)
        atoms.set_constraint(FixAtoms(indices=[0, 2]))
        images.append(atoms)

    reactant, product = images[0], images[-1]
    reactant.calc = Mandacaru(**BASE, seed=SEEDS["reactant"], txt=f"{path}_reactant.log")
    product.calc = Mandacaru(**BASE, seed=SEEDS["product"], txt=f"{path}_product.log")
    reactant.get_potential_energy()
    product.get_potential_energy()

    first = []
    for number in range(1, INTERIOR + 1):
        donor = {"transfer_from": images[number - 1].calc} if recipe == "chain" else {}
        images[number].calc = Mandacaru(
            **BASE, **TRANSFER, **donor,
            seed=SEEDS["images"][number - 1],
            txt=f"{path}_image{number}.log",
        )
        images[number].get_forces()
        first.append(images[number].calc.result.transfer)

    print(
        f"recipe '{recipe}': "
        + ("every image starts from the empty sequence" if recipe == "empty"
           else "image i is seeded from the ansatz of image i - 1")
    )
    for number, record in enumerate(first, start=1):
        if record["accepted"]:
            state = "carried"
        elif refused(record):
            state = "refused: the chain started empty"
        else:
            state = "no seed: the chain started empty"
        print(f"  image {number}: overlap {record.get('confidence', 0.0):.4f}  {state}")

    band = NEB(images, climb=True, k=SPRING, method="improvedtangent")
    optimizer = BFGS(band, maxstep=MAXSTEP, logfile=f"{path}_neb.log")
    seen, evaluations, refusals, changed = [], 0, 0, 0
    converged = False
    for converged in optimizer.irun(fmax=FMAX, steps=STEPS):
        if optimizer.nsteps == 0:
            continue
        for image in images[1:-1]:
            result = image.calc.result
            if any(result is old for old in seen):
                continue
            seen.append(result)
            record = result.transfer
            evaluations += 1
            refusals += refused(record)
            changed += bool(record["architecture_changed"])

    energies = [image.get_potential_energy() for image in images]
    top = energies.index(max(energies))
    forward = (energies[top] - energies[0]) * 1000.0
    reverse = (energies[top] - energies[-1]) * 1000.0
    barriers[recipe] = forward
    status = f"converged in {optimizer.nsteps} steps" if converged else f"NOT converged within {STEPS} steps"
    print(f"  band {status} (fmax {FMAX} eV/A)")
    print(f"  refused transfers: {sum(refused(r) for r in first)}/{INTERIOR} initial, {refusals}/{evaluations} band")
    print(f"  architecture changed in {changed}/{evaluations} band evaluations")
    print("  band (meV): " + "  ".join(f"{(e - energies[0]) * 1000.0:+.1f}" for e in energies))
    print(f"  barrier: forward {forward:.2f} meV, reverse {reverse:.2f} meV (image {top})")
    for image in images:
        image.calc.close()

print(f"forward barriers differ by {abs(barriers['chain'] - barriers['empty']):.2f} meV between the recipes")
