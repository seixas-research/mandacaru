"""A two-atom LiH crystal on four k-points, with forces and stress, on one rank and on several.

Run it as one process and as a group of MPI ranks, and compare the energy lines of the two
run logs (see README.md; the group needs the extension built with MANDACARU_MPI=1):

    python 02_lih_crystal_ranks.py lih_1rank
    mpiexec -n 2 python 02_lih_crystal_ranks.py lih_2ranks

The k-points are split over the ranks, and the energy, forces and stress are those of one
process, bit for bit. Every rank prints them; rank 0 alone writes the run log. Needs the
PAW-LCAO datasets (MANDACARU_PAW_PATH).
"""
import os
import sys
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# The first argument names the run log, so two launches do not overwrite each other.
NAME = sys.argv[1] if len(sys.argv) > 1 else "lih_crystal"
# By default each rank takes its share of the node's threads (MANDACARU_NUM_THREADS or
# OMP_NUM_THREADS override it). A second argument sets the threads of a rank by hand; then
# ranks per node times threads per rank must not exceed the node's cores.
OPTIONS = {"parallelization": {"threads": int(sys.argv[2])}} if len(sys.argv) > 2 else {}
# Optional, set by the batch job (job_script.sh): the memory budget of the node, shared by its
# ranks; an SCF checkpoint written every 5 iterations; a checkpoint to resume from.
if "NODE_MEMORY_BYTES" in os.environ:
    OPTIONS["resources"] = {"memory_limit_bytes": int(os.environ["NODE_MEMORY_BYTES"])}
if "CHECKPOINT_FILE" in os.environ:
    OPTIONS.update(checkpoint=os.environ["CHECKPOINT_FILE"], checkpoint_every=5)
if "RESUME_FILE" in os.environ:
    OPTIONS["resume"] = os.environ["RESUME_FILE"]

# A triclinic cell: no lattice symmetry, so the four k-points of the mesh all remain.
atoms = Atoms("LiH",
              cell=[[6.0, 0.0, 0.0], [0.4, 5.8, 0.0], [0.3, 0.2, 5.6]],
              pbc=True,
              positions=[[2.0, 2.1, 2.2], [3.5, 2.2, 2.0]])
atoms.calc = Mandacaru(method="dft",
                       xc="lda",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.55,
                       kpts={"size": (2, 2, 1), "gamma": True},
                       smearing={"method": "fermi-dirac", "width": 0.1},
                       symmetry=False,
                       trace=False,
                       txt=os.path.join(DATA, f"{NAME}.txt"),
                       **OPTIONS)
print(f"LiH crystal, LDA: E = {atoms.get_potential_energy():.9f} eV")
print("forces (eV/angstrom):")
print(atoms.get_forces())
print("stress (eV/angstrom^3):")
print(atoms.get_stress())
