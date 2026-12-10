"""Task lists of della/fixa: every (code, p) point of the Localinf decoder in the fixed-code sweep
(results/fix/points.json), one shard per line "<code> <p> <shard>", shards 0, 1, ... as in della/fix (same shots).
Tasks per point: the core-hours for 100 failures, capped at 10 (the --capsecs of the job), in tasks of 1.75 h, with
the failure rate of the always variant taken as the original one divided by 20 (rate < 0.5%), 2.5 (< 10%) or 1.3
(the reductions on hgp56_n120 in della/unstick) and the time per shot of the original sweep.  One list per memory
class (the regions of the code take up to 7.3 GB): tasks_<mem>.txt.
python della/fixa/make_tasks.py [--topup]      (from the repository root)
--topup: tasks_<mem>_topup.txt, shards 100, 101, ... that bring every point to 6 tasks; a task whose point has met its
stopping rule exits at once, so these only add work where a point still needs it.  Submitted 2026-11-16 21:40
(jobs 17742574-76); the 4G list was cut to shards 100-101 (tasks_4G_topup2.txt, job 17742583) to stay under
the QOS limit on submitted jobs per user (about 1000).
"""
import json
import math
from collections import defaultdict

MEM = {"4G": ["hgp56_n60", "hgp56_n120", "hgp56_n150", "hgp56_n180", "hgp510_n50", "hgp510_n100", "hgp510_n150"],
       "6G": ["hgp56_n240", "hgp510_n200"], "8G": ["hgp56_n300", "hgp510_n250"], "11G": ["hgp56_n360", "hgp510_n300"]}
BP = {"56": "t50R2r21", "510": "t50R2r32"}


def main():
    import sys
    topup = "--topup" in sys.argv
    rows = json.load(open("results/fix/points.json"))
    out, hours = defaultdict(list), 0.0
    for r in sorted(rows, key=lambda r: (-r["N"], r["p"])):
        if r["dec"] != BP[r["family"]]:
            continue
        code = f"hgp{r['family']}_n{r['n']}"
        ler = max(r["fail"], 1) / r["shots"]
        ler_a = ler / (20 if ler < 5e-3 else (2.5 if ler < 0.1 else 1.3))
        cost = min(100 / ler_a * r["t_mean"] / 3600, 10.0)
        hours += cost
        T = min(6, max(1, math.ceil(cost / 1.75)))
        mem = next(m for m, c in MEM.items() if code in c)
        out[mem] += [f"{code} {r['p']:g} {t}" for t in (range(100, 100 + 6 - T) if topup else range(T))]
    for mem, lines in out.items():
        if lines:
            name = f"tasks_{mem}" + ("_topup" if topup else "") + ".txt"
            open(f"della/fixa/tasks/{name}", "w").write("\n".join(lines) + "\n")
            print(f"{name}: {len(lines)} tasks")
    print(f"expected about {hours:.0f} core-hours")


if __name__ == "__main__":
    main()
