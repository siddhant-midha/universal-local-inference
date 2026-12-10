#!/bin/bash
#SBATCH --job-name=uli-dist
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/dist_%A_%a.out
# Classical distance of code number SLURM_ARRAY_TASK_ID of codes.txt (scripts/distance.py): exact for k <= 40, else an
# upper bound from a 90-minute randomized search.  Appends one JSON line to distances.jsonl.
#   sbatch --account=<account> --array=9-13 distance.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fix
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
CODE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/codes.txt)
$PY -m scripts.distance codes/$CODE.npz --exact-max-k 40 --secs 5400 >> $BASE/distances.jsonl
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
