#!/bin/bash
# Copy the code, the seven codes, the job scripts and the task lists to the job directory on Della (run from the
# repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-fix
ssh -o BatchMode=yes della "mkdir -p $R/code/codes $R/logs $R/tasks $R/out"
rsync -a --delete --exclude='__pycache__' -e "ssh -o BatchMode=yes" uli scripts della:$R/code/
rsync -a -e "ssh -o BatchMode=yes" $(sed 's|^|codes/|; s|$|.npz|' della/fix/codes.txt) della:$R/code/codes/
rsync -a -e "ssh -o BatchMode=yes" della/fix/*.slurm della/fix/codes.txt della:$R/
rsync -a -e "ssh -o BatchMode=yes" della/fix/tasks/ della:$R/tasks/
