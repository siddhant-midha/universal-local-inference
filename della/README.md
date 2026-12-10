# Cluster jobs

The Slurm jobs behind the results in the README, run on Princeton's Della cluster. Every job is an array: one line
of a task list per array task, resumable shards, outputs in `$ULI_SCRATCH/jobs/<job dir>/out` and a copy of the
code in `$ULI_SCRATCH/jobs/<job dir>/code`. Each folder has

- `sync.sh`: copies `uli/`, `scripts/`, the codes, the job script and the task lists to the job directory;
- `job.slurm`: the array job; submit from the job directory with
  `sbatch --account=<account> --array=1-N --export=ALL,TASKS=<task list> job.slurm`
  (a time limit above 1 h keeps the tasks out of Della's test QOS, which runs two at a time);
- `pull.sh`: copies the shard files back to `$ULI_LOCAL/<job dir>/out` and rebuilds the data and figure in `results/`;
- `tasks/` (or `make_tasks.py`): the task lists as they were run.

Settings: `ULI_SCRATCH` (the scratch directory on the cluster), `ULI_LOCAL` (local copies, default `~/uli-runs`),
`ULI_PY` (the Python on the cluster, default `python`), `PY` (the local Python). The scripts reach the cluster as
`ssh della`.

| folder | job dir | what | runner |
|---|---|---|---|
| `fix/` | `uli-fix` | SSF on the (5,6) and (5,10) expander codes, with the decode time per shot; `regions.slurm` precomputes the R = 2 regions of each code, `distance.slurm` the distance bounds | `scripts/ens_shard.py` |
| `fixa/` | `uli-fixa` | Localinf (`t50R2r21a`, `t50R2r32a`) on the same shots | `scripts/ens_shard.py` |
| `fixlow/` | `uli-fixlow` | the low-p tail of both, pooled into `fix` and `fixa` | `scripts/ens_shard.py` |
| `hyp/` | `uli-hyp` | the {5,3,3,5} hyperbolic codes (`build.slurm` builds n = 90000): Localinf and the BP of Breuckmann-Londe | `scripts/ens_shard.py` |
| `mitten/` | `uli-mitten` | the Mitten codes: Localinf, BP min-sum, BP product-sum, BP-OSD | `scripts/xz_shard.py` |
| `bb/` | `uli-bb` | the bivariate bicycle codes: the same four decoders | `scripts/xz_shard.py` |
| `gb/` | `uli-gb` | the generalized bicycle codes: the same four decoders | `scripts/xz_shard.py` |

The task lists of `fix/` were sized from the decode times of earlier exploratory sweeps, which are not part of this
repository; the lists themselves are kept as they were run. The Mitten, BB and GB data also pool runs made with a
standalone copy of the same runner (job dirs `mitten-li`, `bb-li` and `pk-li`); `scripts/xz_shard.py` reproduces their shards
shot for shot.
