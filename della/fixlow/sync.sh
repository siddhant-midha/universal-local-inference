#!/bin/bash
# Copy the code, the six codes, the job script and the task lists to Della (run from the repository root).  Stops on
# the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fixlow
ssh -o BatchMode=yes della "mkdir -p $R/code/codes $R/logs $R/tasks"
rsync -a --delete --exclude='__pycache__' -e "ssh -o BatchMode=yes" uli scripts della:$R/code/
rsync -a -e "ssh -o BatchMode=yes" codes/hgp56_n60.npz codes/hgp56_n120.npz codes/hgp56_n150.npz codes/hgp510_n50.npz \
    codes/hgp510_n100.npz codes/hgp510_n150.npz della:$R/code/codes/
rsync -a -e "ssh -o BatchMode=yes" della/fixlow/job.slurm della:$R/
rsync -a -e "ssh -o BatchMode=yes" della/fixlow/tasks/ della:$R/tasks/
