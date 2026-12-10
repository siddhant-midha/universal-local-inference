#!/bin/bash
# Queue counts, copy the shard files to $ULI_LOCAL/uli-hyp/out, redraw results/hyp/sweep (run from the repository
# root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-hyp
L=${ULI_LOCAL:-$HOME/uli-runs}/uli-hyp
PY="${PY:-python}"
ssh -o BatchMode=yes della "squeue --me -h -n uli-hyp -o '%T' | sort | uniq -c | tr '\n' ' '; echo"
mkdir -p $L/out
rsync -a --exclude='*.tmp' -e "ssh -o BatchMode=yes" della:$R/out/ $L/out/
$PY -m plot_scripts.hyp_sweep $L/out results/hyp/sweep
