"""Task list of della/bb: the bivariate bicycle codes [[144,12,12]] and [[288,12,18]] x p x decoder, Localinf on the
whole graph with rho = 9 (t100R9r9a), BP-OSD, BP min-sum, BP product-sum.  Shards from 100 on (shards 0-7 are the
first runs, job dir bb-li, on the same shot streams).  Low p on n = 288 gets 40 Localinf and 20 BP-OSD shards.
Every shard stops at its failure cap or after 3300 s.  Lines "<code> <p> <decoder> <shard> <max failures>".
python della/bb/make_tasks.py      (from the repository root)
"""
lines = []
for p in (0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06):
    for d, ns, mf in (("t100R9r9a", 8, 25), ("bposd", 8, 25), ("bp_ms", 2, 100), ("bp_ps", 2, 100)):
        lines += [f"bb_n144 {p:g} {d} {s} {mf}" for s in range(100, 100 + ns)]
for p in (0.01, 0.0125, 0.015, 0.0175, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06):
    low = p <= 0.02
    for d, ns, mf in (("t100R9r9a", 40 if low else 8, 5 if low else 25), ("bposd", 20 if low else 8, 10 if low else 25),
                      ("bp_ms", 2, 100), ("bp_ps", 2, 100)):
        lines += [f"bb_n288 {p:g} {d} {s} {mf}" for s in range(100, 100 + ns)]
open("della/bb/tasks/tasks.txt", "w").write("\n".join(lines) + "\n")
print(f"tasks.txt: {len(lines)} tasks")
