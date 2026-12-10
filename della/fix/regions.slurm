#!/bin/bash
#SBATCH --job-name=uli-reg
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:15:00
#SBATCH --output=logs/reg_%A_%a.out
# Precompute the R = 2 region of every check (uli/regions.py) for code number SLURM_ARRAY_TASK_ID of codes.txt,
# into $ULI_SCRATCH/regions/<code>_R2 (scratch: up to 2.6 GB per code).
#   sbatch --account=<account> --array=1-7 regions.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fix
REG=$ULI_SCRATCH/regions
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
CODE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/codes.txt)
mkdir -p $REG
echo "$(date) $(hostname) $CODE"
$PY -m uli.regions codes/$CODE.npz $REG/${CODE}_R2
du -sh $REG/${CODE}_R2
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
