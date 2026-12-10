#!/bin/bash
#SBATCH --job-name=uli-gb
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%A_%a.out
# The generalized bicycle codes (codes/gb): Localinf (t100R9r9a), BP min-sum, BP product-sum and BP-OSD, X and Z errors of rate p
# (scripts/xz_shard.py).  Line SLURM_ARRAY_TASK_ID of tasks/$TASKS = "<code> <p> <decoder> <shard> <max failures>".
#   sbatch --account=<account> --array=1-N --export=ALL,TASKS=tasks.txt job.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-gb
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
read CODE P DEC SH MF < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/tasks/$TASKS)
echo "$(date) $(hostname) $CODE p=$P $DEC shard $SH"
$PY -m scripts.xz_shard --code codes/gb/$CODE.npz --p $P --dec $DEC --shard $SH --maxfail $MF \
    --maxsecs ${MAXSECS:-3300} --out $BASE/out
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
echo "$(date) finished"
