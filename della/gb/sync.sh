#!/bin/bash
# Copy the code, the GB code files, the job script and the task list to the job directory on Della (run from the
# repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-gb
ssh -o BatchMode=yes della "mkdir -p $R/code/codes/gb $R/logs $R/out $R/tasks"
rsync -a --delete --exclude='__pycache__' -e "ssh -o BatchMode=yes" uli scripts della:$R/code/
rsync -a -e "ssh -o BatchMode=yes" codes/gb/ della:$R/code/codes/gb/
rsync -a -e "ssh -o BatchMode=yes" della/gb/job.slurm della:$R/
rsync -a -e "ssh -o BatchMode=yes" della/gb/tasks/ della:$R/tasks/
