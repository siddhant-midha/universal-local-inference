#!/bin/bash
# Queue counts, copy the shard files to $ULI_LOCAL/uli-mitten/out, rebuild results/mitten/sweep_points.json and the
# figure (run from the repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-mitten
L=${ULI_LOCAL:-$HOME/uli-runs}/uli-mitten
PY="${PY:-python}"
ssh -o BatchMode=yes della "squeue --me -h -n uli-mitten -o '%T' | sort | uniq -c | tr '\n' ' '; echo"
mkdir -p $L/out
rsync -a --exclude='*.tmp' -e "ssh -o BatchMode=yes" della:$R/out/ $L/out/
$PY -m scripts.xz_points results/mitten/sweep_points.json 630,780,975 $L/out
$PY -m plot_scripts.xz_pub mitten results/mitten/sweep_points.json results/mitten/fig_pub
