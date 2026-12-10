#!/bin/bash
# Copy the code, the Mitten code files, the job script and the task list to the job directory on Della (run from the
# repository root).  Stops on the first ssh failure.
set -e
R=${ULI_SCRATCH:?set ULI_SCRATCH to your scratch directory on the cluster}/jobs/uli-mitten
ssh -o BatchMode=yes della "mkdir -p $R/code/codes/mitten $R/logs $R/out $R/tasks"
rsync -a --delete --exclude='__pycache__' -e "ssh -o BatchMode=yes" uli scripts della:$R/code/
rsync -a -e "ssh -o BatchMode=yes" codes/mitten/ della:$R/code/codes/mitten/
rsync -a -e "ssh -o BatchMode=yes" della/mitten/job.slurm della:$R/
rsync -a -e "ssh -o BatchMode=yes" della/mitten/tasks/ della:$R/tasks/
