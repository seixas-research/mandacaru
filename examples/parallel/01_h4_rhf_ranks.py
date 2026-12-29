"""H4 chain, restricted Hartree-Fock: the same energy on one rank and on several.

Run it as one process and as a group of MPI ranks, and compare the energy lines of the two
run logs (see README.md; the group needs the extension built with MANDACARU_MPI=1):

    python 01_h4_rhf_ranks.py h4_1rank
    mpiexec -n 2 python 01_h4_rhf_ranks.py h4_2ranks

The ranks come from the launcher, never from an option of Mandacaru. Every rank runs this
script and prints the energy; rank 0 alone writes the run log. The all-electron NAO-AE
single-zeta basis is a quick parity check of the split, not an energy to cite.
"""
import os
import sys
from ase import Atoms
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# The first argument names the run log, so two launches do not overwrite each other.
NAME = sys.argv[1] if len(sys.argv) > 1 else "h4_rhf"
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

atoms = Atoms("H4", positions=[[3.0, 3.0, 2.2 + 0.9 * i] for i in range(4)],
              cell=[6.0, 6.0, 7.5])
atoms.calc = Mandacaru(method="rhf",
                       basis={"name": "NAO-AE", "size": "SZ"},
                       grid_spacing=0.4,
                       trace=False,
                       txt=os.path.join(DATA, f"{NAME}.txt"),
                       **OPTIONS)
print(f"H4 chain, RHF: E = {atoms.get_potential_energy():.9f} eV")
