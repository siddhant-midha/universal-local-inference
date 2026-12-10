#!/bin/bash
# Copy the code, the BB code files, the job script and the task list to the job directory on Della (run from the
# repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-bb
ssh -o BatchMode=yes della "mkdir -p $R/code/codes/bb $R/logs $R/out $R/tasks"
rsync -a --delete --exclude='__pycache__' -e "ssh -o BatchMode=yes" uli scripts della:$R/code/
rsync -a -e "ssh -o BatchMode=yes" codes/bb/ della:$R/code/codes/bb/
rsync -a -e "ssh -o BatchMode=yes" della/bb/job.slurm della:$R/
rsync -a -e "ssh -o BatchMode=yes" della/bb/tasks/ della:$R/tasks/
