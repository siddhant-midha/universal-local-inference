#!/bin/bash
# Queue counts, copy the shard files to $ULI_LOCAL/uli-bb/out, rebuild results/bb/sweep_points.json (with the first
# runs in $ULI_LOCAL/bb-li/out) and the figure (run from the repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-bb
L=${ULI_LOCAL:-$HOME/uli-runs}/uli-bb
PY="${PY:-python}"
ssh -o BatchMode=yes della "squeue --me -h -n uli-bb -o '%T' | sort | uniq -c | tr '\n' ' '; echo"
mkdir -p $L/out
rsync -a --exclude='*.tmp' -e "ssh -o BatchMode=yes" della:$R/out/ $L/out/
$PY -m scripts.xz_points results/bb/sweep_points.json 144,288 $L/out ${ULI_LOCAL:-$HOME/uli-runs}/bb-li/out
$PY -m plot_scripts.xz_pub bb results/bb/sweep_points.json results/bb/fig_pub
