#!/bin/bash
# Queue counts, copy the shard files to $ULI_LOCAL/uli-gb/out, rebuild results/gb/sweep_points.json (with the first
# runs in $ULI_LOCAL/pk-li) and the figure (run from the repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-gb
L=${ULI_LOCAL:-$HOME/uli-runs}/uli-gb
F=${ULI_LOCAL:-$HOME/uli-runs}/pk-li
PY="${PY:-python}"
ssh -o BatchMode=yes della "squeue --me -h -n uli-gb -o '%T' | sort | uniq -c | tr '\n' ' '; echo"
mkdir -p $L/out
rsync -a --exclude='*.tmp' -e "ssh -o BatchMode=yes" della:$R/out/ $L/out/
$PY -m scripts.xz_points results/gb/sweep_points.json 900,1800 $L/out $F/out_low $F/out_fam $F/out
$PY -m plot_scripts.xz_pub gb results/gb/sweep_points.json results/gb/fig_pub
