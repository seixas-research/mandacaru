"""Collinear proton transfer in H3+ with a nudged elastic band over VASQA energies and forces.

Three protons sit on a line in an 8 Angstrom cell, the two end protons fixed at z = 2.0
and 6.0 Angstrom.  In the reactant the middle proton sits at z = 3.1667 and in the product
at z = 4.8333: [H-H...H]+ to [H...H-H]+.  (With the end protons 3 Angstrom apart or closer
the chain has no barrier.)

The band is built to move.  The five interior images are unevenly spaced along the line (the
gaps run from 0.1666 to 0.4167 Angstrom) and sit 0.20 Angstrom off it in x.  An evenly spaced
band on the axis has no force along the path and no spring force, so it is converged at its
first evaluation and never exercises the optimizer or the carried ansatz.  This one takes
about five BFGS steps of ASE's climbing-image NEB; the image nearest the center climbs and is
the highest.

ASE's NEB wants one calculator per image.  Every interior image gets its own
``Mandacaru(method="vasqa", transfer=True)``, so at each band iteration it re-relaxes its own
previous ansatz.  The script runs the band twice, with the two ways to start the first
calculation of an image:

  empty  every image starts from the empty sequence (``transfer=True`` alone);
  chain  ``transfer_from`` seeds image i from the calculator of image i - 1, so the images are
         built and evaluated in order (a donor must hold a result when the calculator that
         uses it is built).  The reactant seeds image 1.

Neither recipe is preferred.  In four seed sets on this band the barriers of the two recipes
agreed to within 0.1 meV, and none of the 200 transfers of the band iterations was refused
(orbital overlaps 0.9945 to 1.0000).  In the chain recipe, the step into image 4 (the 0.4167
Angstrom gap, orbital overlap 0.8618) falls under the default ``transfer_threshold`` of 0.9,
is refused, and image 4 starts from the empty sequence.  Image 4 is the highest image, so the
agreement does not measure what neighbor seeding does at the barrier.  Every refusal is
counted below: a refusal is a recorded transfer that was not accepted with a confidence above
zero, whether the orbital overlap fell under the threshold, the carried ansatz was empty, or the
carried state did not improve the reference after relaxation.  ``transfer=True`` keeps a chain
that missed the common optimum from one iteration to the next (5.8 and 14.3 meV in the four
sets, never the climbing image).  With the canonical comparison, one run of this script
counted ``architecture_changed`` in 9 of 25 band-iteration evaluations with the empty start
and 12 of 25 with the chain.  The four seed sets counted 46 and 45 of 100 under an earlier
rule for the flag.

Every calculation is PAW-LCAO, the basis whose forces are the ones to trust.  H4 (the
automerization of a rectangle through the square) was not used because its transfer is
refused at the square, at an orbital overlap of about 1e-13, for any threshold.
"""
import os
from ase import Atoms
from ase.constraints import FixAtoms
from ase.mep import NEB
from ase.optimize import BFGS
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# Middle-proton positions (x, y, z) in Angstrom: the reactant, the five interior images (0.20
# off the line, unevenly spaced) and the product.  The positions are written out, not
# interpolated: an interpolated band is evenly spaced and on the line, and does not move.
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
FMAX, STEPS, MAXSTEP, SPRING = 0.1, 40, 0.1, 0.1     # eV/A, optimizer steps, A, eV/A^2

BASE = dict(method="vasqa",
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
            parallelization={"threads": 4})
TRANSFER = dict(transfer=True,
                transfer_threshold=0.9,             # the default
                transfer_steps=6,
                transfer_temperature={"initial": 5e-3, "final": 1e-3})


def proton_chain(middle):
    """H3 on a line along z, the end protons fixed at 2.0 and 6.0 Angstrom, the middle one at `middle`."""
    atoms = Atoms("H3", positions=[[4.0, 4.0, 2.0], list(middle), [4.0, 4.0, 6.0]],
                  cell=[8.0, 8.0, 8.0])
    atoms.set_constraint(FixAtoms(indices=[0, 2]))
    return atoms


def refused(record):
    """A transfer record that was not accepted, with a confidence above zero.

    That is an orbital overlap under the threshold, an empty carried ansatz (confidence 1.0, no
    overlap computed), or a carried state that did not improve the reference after relaxation
    (`accepted` is False then too).  The first calculation of a chain that starts empty has no
    ansatz to carry (confidence 0) and is not a refusal.
    """
    return (not record["accepted"]) and record.get("confidence", 0.0) > 0.0


def run_band(recipe):
    """Build the band, relax it and print what it did.  `recipe` is "empty" or "chain".

    Returns the forward barrier in meV."""
    path = os.path.join(DATA, f"h3p_{recipe}")
    images = [proton_chain(middle) for middle in MIDDLE]
    reactant, product = images[0], images[-1]
    reactant.calc = Mandacaru(**BASE, seed=SEEDS["reactant"], txt=f"{path}_reactant.log")
    product.calc = Mandacaru(**BASE, seed=SEEDS["product"], txt=f"{path}_product.log")
    reactant.get_potential_energy()                   # the first donor must have a result
    product.get_potential_energy()

    first = []
    for number in range(1, INTERIOR + 1):             # in order: each donor has a result
        donor = {"transfer_from": images[number - 1].calc} if recipe == "chain" else {}
        images[number].calc = Mandacaru(**BASE, **TRANSFER, **donor,
                                        seed=SEEDS["images"][number - 1],
                                        txt=f"{path}_image{number}.log")
        images[number].get_forces()                   # the first calculation of the image
        first.append(images[number].calc.result.transfer)

    print(f"recipe '{recipe}': " + ("every image starts from the empty sequence" if recipe == "empty"
                                    else "image i is seeded from the ansatz of image i - 1"))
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
            continue                                  # repeats the evaluation of the first calculation
        for image in images[1:-1]:
            result = image.calc.result
            if any(result is old for old in seen):
                continue                              # the last check repeats the last evaluation
            seen.append(result)
            record = result.transfer
            evaluations += 1
            refusals += refused(record)
            changed += bool(record["architecture_changed"])

    energies = [image.get_potential_energy() for image in images]
    top = energies.index(max(energies))
    forward = (energies[top] - energies[0]) * 1000.0
    reverse = (energies[top] - energies[-1]) * 1000.0
    if converged:
        print(f"  band converged in {optimizer.nsteps} optimizer steps: the NEB forces are below {FMAX} eV/A")
    else:
        print(f"  band NOT converged within {STEPS} steps (fmax {FMAX} eV/A): "
              "the barrier below is that of the last band, not a converged one")
    print(f"  refused transfers: {sum(refused(record) for record in first)} of {INTERIOR} "
          f"in the first calculations, {refusals} of {evaluations} in the band iterations")
    print(f"  architecture changed in {changed} of {evaluations} band-iteration evaluations")
    print("  band (meV above the reactant): "
          + "  ".join(f"{(energy - energies[0]) * 1000.0:+.1f}" for energy in energies))
    print(f"  barrier: forward {forward:.2f} meV, reverse {reverse:.2f} meV (image {top} is the highest)")
    for image in images:
        image.calc.close()
    return forward


barriers = {recipe: run_band(recipe) for recipe in ("empty", "chain")}
print(f"forward barriers differ by {abs(barriers['chain'] - barriers['empty']):.2f} meV between the recipes")
