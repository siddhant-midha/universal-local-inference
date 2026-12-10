#!/bin/bash
#SBATCH --job-name=uli-hypbuild
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/build_%j.out
# Build the {5,3,3,5} hyperbolic code of the ideal (sqrt 5), n = 90 000 (uli.hyperbolic "r5"), then k = N - rank H_X
# - rank H_Z, which also caches the echelon form of H_Z used for the logical test (codes/<name>.npz.hz_echelon.npz).
#   sbatch --account=<account> build.slurm
set -e
BASE=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-hyp
cd $BASE/code
PY=${ULI_PY:-python}
export NUMBA_NUM_THREADS=8 NUMBA_CACHE_DIR=/tmp/nb_${SLURM_JOB_ID}
echo "$(date) $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
/usr/bin/time -v $PY -m uli.hyperbolic r5 codes/hyp5335_n90000.npz 2>&1 | grep -v "^\s*\(Page\|Swap\|File\|Socket\|Signal\|Vol\|Invol\|Exit\|Average\|Minor\|Major\|Percent\|System\|User\)"
$PY -c "
import time
from uli.css import CSSCode
C = CSSCode('codes/hyp5335_n90000.npz'); t = time.time()
print('N', C.N, 'm', C.m, 'k =', C.k(), f'({time.time() - t:.0f} s)', flush=True)"
rm -rf /tmp/nb_${SLURM_JOB_ID}
echo "$(date) finished"
