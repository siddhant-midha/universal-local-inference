#!/bin/bash
# Status of the fixed-code sweep: queue counts, copy the shard files to $ULI_LOCAL/uli-fix/out, redraw into
# results/fix.  Run from the repository root:  della/fix/pull.sh [--final]      Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fix
L=${ULI_LOCAL:-$HOME/uli-runs}/uli-fix
P=--partial; [ "$1" = "--final" ] && P=
PY="${PY:-python}"
ssh -o BatchMode=yes della "squeue --me -h -n uli-fix -o '%T %r' | sort | uniq -c | tr '\n' ' '; echo"
mkdir -p $L/out
rsync -a --exclude='*.tmp' -e "ssh -o BatchMode=yes" della:$R/out/ $L/out/
$PY -m plot_scripts.ens_plot $L/out results/fix $P
