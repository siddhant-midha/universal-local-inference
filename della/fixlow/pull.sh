#!/bin/bash
# Status of della/fixlow, then the pulls of della/fix (SSF) and della/fixa (Localinf, and the publication figure),
# which pool the new shards with the old ones.  Run from the repository root:  della/fixlow/pull.sh [--final]
set -e
ssh -o BatchMode=yes della "squeue --me -h -n uli-fixlow -o '%T %r' | sort | uniq -c | tr '\n' ' '; echo"
della/fix/pull.sh $1
della/fixa/pull.sh $1
