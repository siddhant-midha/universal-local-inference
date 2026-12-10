#!/bin/bash
#SBATCH --job-name=uli-hyp
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%A_%a.out
# The {5,3,3,5} hyperbolic codes (uli.hyperbolic): Localinf (t50R2r21a, the always variant) and the BP decoder of
# Breuckmann-Londe (blbp, uli.flood) on the same shots (--paired), Z errors of rate p.  One shard per task, any CPU
# (the CPU of every segment is recorded with its time).  Line SLURM_ARRAY_TASK_ID of tasks/$TASKS = "<code> <p> <shard>".
#   sbatch --account=<account> --mem=<3G | 6G for n = 90000> --array=1-N --export=ALL,TASKS=<file> job.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-hyp
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
read CODE P SH < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/tasks/$TASKS)
echo "$(date) $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) $CODE p=$P shard $SH"
$PY -m scripts.ens_shard --code codes/$CODE.npz --p $P --shard $SH --nshard 1 --decs t50R2r21a,blbp --paired \
    --target 100 --capsecs ${CAPSECS:-36000} --zerofrac ${ZEROFRAC:-0.3} --maxtime ${MAXTIME:-6300} --out $BASE/out
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
echo "$(date) finished"
