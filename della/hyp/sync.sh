#!/bin/bash
# Copy the code, the hyperbolic code files (with the H_Z echelon caches of the two small codes), the job scripts and
# the task lists to the job directory on Della (run from the repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-hyp
ssh -o BatchMode=yes della "mkdir -p $R/code/codes $R/logs $R/out $R/tasks"
rsync -a --delete --exclude='__pycache__' -e "ssh -o BatchMode=yes" uli scripts della:$R/code/
rsync -a -e "ssh -o BatchMode=yes" codes/hyp5335_n9792.npz codes/hyp5335_n19584.npz codes/hyp5335_n90000.npz \
    codes/hyp5335_n9792.npz.hz_echelon.npz codes/hyp5335_n19584.npz.hz_echelon.npz della:$R/code/codes/
rsync -a -e "ssh -o BatchMode=yes" della/hyp/*.slurm della:$R/
rsync -a -e "ssh -o BatchMode=yes" della/hyp/tasks/ della:$R/tasks/
