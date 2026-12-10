#!/bin/bash
#SBATCH --job-name=uli-fixlow
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%A_%a.out
# The low-p tail of the publication figure (della/fixlow/make_tasks.py): one shard of one decoder per task, SSF
# shards into the output folder of della/fix, Localinf (always variant) shards into that of della/fixa, so that the
# existing aggregation pools them; shard ids >= 500 (new errors; the same (code, p, shard) is the same error stream
# for both decoders).  Line SLURM_ARRAY_TASK_ID of tasks/$TASKS = "<code> <p> <shard> <decoder> <capsecs>" (the
# point's cap on pooled decode seconds; --zerofrac 1: no stop for want of failures before it).  Any CPU node (the
# CPU model of every segment is recorded with its decode time).
#   sbatch --account=<account> --array=1-N --export=ALL,TASKS=<file> job.slurm
set -e
J=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs
REG=$ULI_SCRATCH/regions
cd $J/uli-fixlow/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
read CODE P SH D CS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $J/uli-fixlow/tasks/$TASKS)
if [ "$D" = ssf ]; then OUT=$J/uli-fix/out; REGARG=; else OUT=$J/uli-fixa/out; REGARG="--regions $REG/${CODE}_R2"; fi
echo "$(date) $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) $CODE p=$P shard $SH decoder=$D -> $OUT"
$PY -m scripts.ens_shard --code codes/$CODE.npz $REGARG --p $P --shard $SH --nshard 1 \
    --decs $D --target 100 --capsecs $CS --zerofrac 1 --maxtime ${MAXTIME:-6300} --out $OUT
rm -rf /tmp/nb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
echo "$(date) finished"
