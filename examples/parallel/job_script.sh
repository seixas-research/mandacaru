#!/bin/bash
# Batch job template: one Mandacaru calculation over MPI ranks on several nodes.
# The directives are generic (#SCHEDULER); the Slurm spelling is beside each one.
#SCHEDULER --nodes 2                  # Slurm: #SBATCH --nodes=2
#SCHEDULER --ranks-per-node 8         # Slurm: #SBATCH --ntasks-per-node=8
#SCHEDULER --threads-per-rank 4       # Slurm: #SBATCH --cpus-per-task=4
#SCHEDULER --time 02:00:00            # Slurm: #SBATCH --time=02:00:00
#SCHEDULER --job-name mandacaru       # Slurm: #SBATCH --job-name=mandacaru

# Build the extension with the MPI backend once, before the job (Open MPI 4 or 5 and its
# mpicc must be on the PATH or loaded as a module; the default install links no MPI):
#
#     MANDACARU_MPI=1 pip install -e '.[dev]'
#
# On macOS with the Homebrew LLVM clang first on the PATH, add OMPI_CC=/usr/bin/cc.

# Keep these equal to the directives above. The rule: RANKS_PER_NODE * THREADS_PER_RANK must not
# exceed the cores of a node (8 * 4 = 32 cores here), or the workers slow one another down.
NODES=2
RANKS_PER_NODE=8
THREADS_PER_RANK=4
NODE_MEMORY_GB=128                              # the memory of one node, as the scheduler grants it

JOB_ID=${SLURM_JOB_ID:-manual}                  # your scheduler's job id variable
SCRIPT=$HOME/mandacaru/examples/parallel/02_lih_crystal_ranks.py   # the calculation to run
NODE_SCRATCH=/local/scratch/$USER/mandacaru     # a disk local to each node: scratch only
SHARED=$HOME/mandacaru_runs                     # storage every node sees and that outlives the job

source activate mandacaru                         # the environment with the MPI build
export MANDACARU_PAW_PATH=/shared/mandacaru-paw   # only for PAW-LCAO calculations
export TMPDIR=$NODE_SCRATCH                       # scratch files go to the node-local disk
# The threads of each rank. Leave this line out and each rank takes the hardware threads of its
# node divided by the ranks on the node, which is the same number when every core is used.
export MANDACARU_NUM_THREADS=$THREADS_PER_RANK
# The memory budget is the node's, shared by its ranks (resources={"memory_limit_bytes": ...}):
# about 0.9 of the node's memory. The example scripts read it from this variable.
export NODE_MEMORY_BYTES=$(( NODE_MEMORY_GB * 1073741824 * 9 / 10 ))
# The SCF checkpoint goes to shared storage that outlives the job, never to the node-local disk.
# After a walltime kill, submit again with RESUME_FILE set to the same file (any rank count).
export CHECKPOINT_FILE=$SHARED/lih_$JOB_ID.scf
# export RESUME_FILE=$SHARED/lih_<the killed job's id>.scf

mkdir -p "$SHARED"
cd "$SHARED" || exit 1

# One directory per node (the launcher runs this once on each node).
mpiexec -n $NODES --map-by ppr:1:node mkdir -p "$NODE_SCRATCH"

# The ranks come from the launcher: this line is the whole of the parallel layout. Your site may
# want binding flags too (--bind-to, or its scheduler's own launcher for an Open MPI build).
mpiexec -n $(( NODES * RANKS_PER_NODE )) --map-by ppr:$RANKS_PER_NODE:node \
    -x MANDACARU_NUM_THREADS -x MANDACARU_PAW_PATH -x TMPDIR -x NODE_MEMORY_BYTES \
    -x CHECKPOINT_FILE ${RESUME_FILE:+-x RESUME_FILE} \
    python "$SCRIPT" lih_job

mpiexec -n $NODES --map-by ppr:1:node rm -rf "$NODE_SCRATCH"

# The peak memory of each rank is in the scheduler's accounting. Slurm spelling (the per-task
# figure needs the ranks to run as job steps of the scheduler's own launcher):
#     sacct -j "$JOB_ID" --format=JobID,NTasks,MaxRSS,MaxRSSNode,MaxRSSTask,Elapsed
# Rank 0's own peak is also in the [PERFORMANCE] block of its run log (peak_memory_MiB).
command -v sacct > /dev/null && sacct -j "$JOB_ID" --format=JobID,NTasks,MaxRSS,MaxRSSNode,Elapsed
