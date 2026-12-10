#!/bin/bash
#SBATCH --job-name=uli-fix1
#SBATCH --partition=cpu
#SBATCH --constraint=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%A_%a.out
# Same sweep as job.slurm, but one shard per array task (1 core, 5 GB, 2 h), which the scheduler can fit into free
# cores much sooner when the cluster is full.  Line SLURM_ARRAY_TASK_ID of tasks/$TASKS = "<code> <p> <shard>".
#   sbatch --account=<account> --array=1-N --export=ALL,TASKS=<file> job1.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fix
REG=$ULI_SCRATCH/regions
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
read CODE P SH < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/tasks/$TASKS)
case $CODE in hgp56_*) D=ssf,t50R2r21 ;; hgp510_*) D=ssf,t50R2r32 ;; esac
echo "$(date) $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) $CODE p=$P shard $SH decoders=$D"
$PY -m scripts.ens_shard --code codes/$CODE.npz --regions $REG/${CODE}_R2 --p $P --shard $SH --nshard 1 \
    --decs $D --target 100 --capsecs ${CAPSECS:-36000} --zerofrac 0.3 --maxtime ${MAXTIME:-6300} --out $BASE/out
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
echo "$(date) finished"
