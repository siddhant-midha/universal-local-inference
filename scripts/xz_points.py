"""Sum the shard files of scripts/xz_shard.py (and of the first standalone runs, whose files carry the same fields) into
one row per (code, p, decoder): N, p, dec, shots, fail, stall (sectors left with a syndrome), wrong (sectors with a
logical residual), shards, secs.  A shard (n, p, decoder, shard index) that appears in several directories is counted
once.  The first runs (della job dirs mitten-li, bb-li) name Localinf li50, which is t50R2a.
python -m scripts.xz_points <out.json> <n,n,...> <shard dir> [<shard dir> ...]
"""
import glob
import json
import sys
from collections import defaultdict

out, ns, srcs = sys.argv[1], {int(x) for x in sys.argv[2].split(",")}, sys.argv[3:]
agg = defaultdict(lambda: dict(shots=0, fail=0, stall=0, wrong=0, shards=0, secs=0.0))
seen = set()
for src in srcs:
    for f in sorted(glob.glob(f"{src}/*.json")):
        s = json.load(open(f))
        dec = {"li50": "t50R2a"}.get(s["decoder"], s["decoder"])
        key = (s["n"], s["p"], dec, s["shard"])
        if s["n"] not in ns or key in seen:
            continue
        seen.add(key)
        a = agg[key[:3]]
        for k, k_ in (("shots", "shots"), ("fail", "fail"), ("stall", "unsat"), ("wrong", "wrong"), ("secs", "secs")):
            a[k] += s[k_]
        a["shards"] += 1
rows = [dict(N=n, p=p, dec=d, **{**v, "secs": round(v["secs"], 1)}) for (n, p, d), v in sorted(agg.items())]
json.dump(rows, open(out, "w"), indent=0)
print(f"{out}: {len(rows)} points")
