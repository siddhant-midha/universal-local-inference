"""Task list of della/gb: the generalized bicycle codes [[900,50,15]] and [[1800,50]] x p x decoder, Localinf on the
whole graph with rho = 9 (t100R9r9a), BP-OSD, BP min-sum and BP product-sum.  Shards from 100 on (lower shard ids are
the first runs, job dir pk-li, on the same shot streams); p <= 2.5% gets 40 Localinf and 20 BP-OSD shards, and
tasks_top.txt adds Localinf shards from 200 on at p = 3% and 3.5% on n = 1800.  Every shard stops at its failure cap
or after 3300 s.  Lines "<code> <p> <decoder> <shard> <max failures>".
python della/gb/make_tasks.py      (from the repository root)
"""
lines = []
for code in ("gb_n1800", "gb_n900"):
    for p in (0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05):
        low, mid = p <= 0.025, p <= 0.035
        for d, ns, mf in (("t100R9r9a", 40 if low else (16 if mid else 8), 5 if low else 25),
                          ("bposd", 20 if low else 6, 10 if low else 25), ("bp_ms", 1, 100), ("bp_ps", 1, 100)):
            lines += [f"{code} {p:g} {d} {s} {mf}" for s in range(100, 100 + ns)]
open("della/gb/tasks/tasks.txt", "w").write("\n".join(lines) + "\n")
top = [f"gb_n1800 {p:g} t100R9r9a {s} 3" for p, ns in ((0.03, 80), (0.035, 16)) for s in range(200, 200 + ns)]
open("della/gb/tasks/tasks_top.txt", "w").write("\n".join(top) + "\n")
print(f"tasks.txt: {len(lines)} tasks, tasks_top.txt: {len(top)} tasks")
