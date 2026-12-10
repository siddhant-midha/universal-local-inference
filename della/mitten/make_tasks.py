"""Task list of della/mitten: the three largest Mitten codes x p x decoder.  Localinf (t50R2a) 8 shards per point,
each stopping at 25 failures; BP min-sum and product-sum 1 shard, 200 failures; BP-OSD 4 shards, 50 failures; every
shard also stops after 3300 s.  Lines "<code> <p> <decoder> <shard> <max failures>".
python della/mitten/make_tasks.py      (from the repository root)
"""
P = [0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]
CODES = ["mitten_n630", "mitten_n780", "mitten_n975"]
DECS = [("t50R2a", 8, 25), ("bp_ms", 1, 200), ("bp_ps", 1, 200), ("bposd", 4, 50)]
lines = [f"{c} {p:g} {d} {s} {mf}" for c in CODES for p in P for d, ns, mf in DECS for s in range(ns)]
open("della/mitten/tasks/tasks.txt", "w").write("\n".join(lines) + "\n")
print(f"tasks.txt: {len(lines)} tasks")
