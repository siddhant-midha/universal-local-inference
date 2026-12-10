#!/bin/bash
#SBATCH --job-name=uli-fixa
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%A_%a.out
# The fixed-code sweep of the publication figure again, with the local-inference decoder without the gain rule
# (t50R2r21a for (5,6), t50R2r32a for (5,10); uli.decoder nonimproving="always"), on the shots of della/fix (same
# seeds and shard ids).  One shard per task; any CPU node: the CPU model of every segment is recorded with its decode
# time (scripts/ens_shard.py, hosts[i].secs).  Line SLURM_ARRAY_TASK_ID of tasks/$TASKS = "<code> <p> <shard>".
#   sbatch --account=<account> --mem=<from the task list name> --array=1-N --export=ALL,TASKS=<file> job.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fixa
REG=$ULI_SCRATCH/regions
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
read CODE P SH < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/tasks/$TASKS)
case $CODE in hgp56_*) D=t50R2r21a ;; hgp510_*) D=t50R2r32a ;; esac
echo "$(date) $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) $CODE p=$P shard $SH decoders=$D"
$PY -m scripts.ens_shard --code codes/$CODE.npz --regions $REG/${CODE}_R2 --p $P --shard $SH --nshard 1 \
    --decs $D --target 100 --capsecs ${CAPSECS:-36000} --zerofrac 0.3 --maxtime ${MAXTIME:-6300} --out $BASE/out
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
echo "$(date) finished"
