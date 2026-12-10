#!/bin/bash
# Status of della/fixa: queue counts, copy the shard files to $ULI_LOCAL/uli-fixa/out, aggregate into
# results/fixa/points.json and redraw the publication figure (SSF from results/fix, Localinf from results/fixa).
# Run from the repository root:  della/fixa/pull.sh [--final]      Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fixa
L=${ULI_LOCAL:-$HOME/uli-runs}/uli-fixa
P=--partial; [ "$1" = "--final" ] && P=
PY="${PY:-python}"
ssh -o BatchMode=yes della "squeue --me -h -n uli-fixa -o '%T' | sort | uniq -c | tr '\n' ' '; echo"
mkdir -p $L/out
rsync -a --exclude='*.tmp' -e "ssh -o BatchMode=yes" della:$R/out/ $L/out/
$PY -m plot_scripts.ens_plot $L/out results/fixa $P
$PY -m plot_scripts.paper_fig results/fix/points.json results/fixa/points.json results/fixa/fig_paper --bp a
