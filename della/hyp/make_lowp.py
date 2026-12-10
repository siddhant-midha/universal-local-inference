"""Round 2 of della/hyp (2026-11-17): more shots at p < 2% where Localinf has few failures.  New shards 100, 101, ...
(new shots) pooled with round 1 in the same point directories; the time cap of a point is raised by its budget
(CAPSECS = 36000 + budget core-seconds; the cap counts the decode time of the slower decoder over all shards), and
the stop on zero failures is off (ZEROFRAC=1).  Tasks of 1.7 decode-hours.  One list per point: tasks/lowp_<code>_p<p>.txt
python della/hyp/make_lowp.py      (prints the sbatch lines)
"""
import math

BUDGET = {("hyp5335_n19584", 0.005): 20, ("hyp5335_n19584", 0.01): 50, ("hyp5335_n19584", 0.015): 150,
          ("hyp5335_n90000", 0.005): 20, ("hyp5335_n90000", 0.01): 150, ("hyp5335_n90000", 0.015): 80}
for (code, p), h in BUDGET.items():
    T = math.ceil(h / 1.7)
    name = f"lowp_{code}_p{p:g}.txt"
    open(f"della/hyp/tasks/{name}", "w").write("\n".join(f"{code} {p:g} {100 + t}" for t in range(T)) + "\n")
    mem = "6G" if "90000" in code else "3G"
    print(f"sbatch --account=<account> --mem={mem} --array=1-{T} --export=ALL,TASKS={name},CAPSECS={36000 + 3600 * h},ZEROFRAC=1 job.slurm")
