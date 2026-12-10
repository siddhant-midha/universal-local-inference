#!/bin/bash
#SBATCH --job-name=uli-fix
#SBATCH --partition=cpu
#SBATCH --constraint=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%A_%a.out
# Fixed codes, one per size, up to N ~ 50,000: (5,6) n = 60, 120, 180 and (5,10) n = 50, 100, 150, 200.  SSF and the
# BP decoder [R = 2, synchronous, <= 50 rounds with early stop, fixed rho, no certificate] on the same errors, with the
# decode time per shot (scripts/ens_shard.py --code --regions).  The BP decoder reads the precomputed region of each
# check (regions.slurm, on scratch), so nothing is built while decoding.  Fixed rho: 21 for (5,6) (t50R2r21), 32 for
# (5,10) (t50R2r32).  One array task = 4 shards (one core each) of one (code, p) point, line SLURM_ARRAY_TASK_ID of
# tasks/$TASKS = "<code> <p> <first shard>".  Each decoder of a point stops at 100 failures, or after 10 core-hours
# (3 with no failure).  AMD Genoa nodes only.  Every shard holds its own copy of the regions (<= 2.6 GB).
#   sbatch --account=<account> --array=1-N --export=ALL,TASKS=tasks_r1.txt job.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fix
REG=$ULI_SCRATCH/regions
cd $BASE/code
PY=${ULI_PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}
read CODE P OFF < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $BASE/tasks/${TASKS:-tasks_r1.txt})
case $CODE in hgp56_*) D=ssf,t50R2r21 ;; hgp510_*) D=ssf,t50R2r32 ;; esac
echo "$(date) $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) $CODE p=$P shards $OFF..$((OFF+3)) decoders=$D"
$PY -m scripts.ens_shard --code codes/$CODE.npz --regions $REG/${CODE}_R2 --p $P --warm --decs $D --out /tmp
echo "$(date) warm-up done"
for k in $(seq 0 3); do
  $PY -m scripts.ens_shard --code codes/$CODE.npz --regions $REG/${CODE}_R2 --p $P --shard $((OFF+k)) --nshard 1 \
      --decs $D --target 100 --capsecs ${CAPSECS:-36000} --zerofrac 0.3 --maxtime ${MAXTIME:-12600} --out $BASE/out &
done
wait
rm -rf /tmp/nb_${SLURM_JOB_ID}
echo "$(date) finished"
