"""Task lists of della/fixlow: the low-p tail of the publication figure on the three smallest codes of each family,
for SSF and Localinf (always variant), added to the shards of della/fix (SSF) and della/fixa (Localinf) so that
results/fix/points.json and results/fixa/points.json pool them.  Shard ids from 500 (della/fix and della/fixa used
0 ... 104): new, independent errors; a given (code, p, shard) is the same error stream for both decoders.

Shards per point: the core-hours for --fails failures at the measured failure rate of the point, or where it has no
failure yet the rate extrapolated from the three lowest points with >= 10 failures (log-log fit), minus the shots already there, at the decode time of the lowest such point scaled
with p (floor 1/2: a fixed cost per shot dominates at low p), in shards of 1.75 core-hours, between --min and --cap. A
shard stops at 100 failures, so a point whose failure rate is higher than the extrapolation costs little. The stopping
rule of scripts/ens_shard pools every shard of a point: each line carries the point's cap on decode seconds
(--capsecs), the seconds already spent there plus 1.75 h per new shard, and the job runs with --zerofrac 1 (no stop
for want of failures before that cap), so old points can be topped up and slow low-p points are not cut short. Lines
"<code> <p> <shard> <dec> <capsecs>", shard-major (every point gets its first shards first).
python della/fixlow/make_tasks.py [--round r] [--fails 20] [--cap 40] [--min 2]   (from the repository root)
Round 1 (job 18026714): defaults.  Round 2: --round 2 --fails 15 --cap 160 --min 0.
"""
import argparse
import json
import math

import numpy as np

CODES = {"hgp56_n60": 6100, "hgp56_n120": 24400, "hgp56_n150": 38125,
         "hgp510_n50": 3125, "hgp510_n100": 12500, "hgp510_n150": 28125}
DEC = {"56": "t50R2r21a", "510": "t50R2r32a"}
# p values (%) per round, decoder and code.  Round 1: new points below the old grid, and old points short of failures.
TARGET1 = {
    "ssf": {"hgp56_n60": [0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.07, 0.05],
            "hgp56_n120": [0.75, 0.5, 0.4, 0.3, 0.2],
            "hgp56_n150": [0.75, 0.6, 0.5, 0.4, 0.3],
            "hgp510_n50": [0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01],
            "hgp510_n100": [0.3, 0.2, 0.1, 0.05, 0.03, 0.02],
            "hgp510_n150": [0.3, 0.2, 0.1, 0.07, 0.05, 0.035]},
    "loc": {"hgp56_n60": [0.85, 0.75, 0.6, 0.5],
            "hgp56_n120": [2.0, 1.75, 1.5, 1.25],
            "hgp56_n150": [2.5, 2.25, 2.0],
            "hgp510_n50": [0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01],
            "hgp510_n100": [0.4, 0.3, 0.2, 0.15, 0.125],
            "hgp510_n150": [0.6, 0.5, 0.4]},
}
# Round 2 (after round 1): the Localinf points below 20 failures, and the shallow SSF tail of the (5,10) d = 6 code
TARGET2 = {
    "ssf": {"hgp510_n50": [0.005, 0.003, 0.002, 0.001]},
    "loc": {"hgp56_n120": [1.75, 1.5, 1.25],
            "hgp56_n150": [2.25, 2.0],
            "hgp510_n100": [0.15, 0.125],
            "hgp510_n150": [0.6, 0.4]},
}
TARGET = {1: TARGET1, 2: TARGET2}
SHARD_HOURS = 1.75


def model(rows):
    """log-log fit of the failure rate over the three lowest points with >= 10 failures, and the time per shot"""
    good = sorted((r for r in rows if r["fail"] >= 10), key=lambda r: r["p"])[:3]
    b, a = np.polyfit(np.log([r["p"] for r in good]), np.log([r["fail"] / r["shots"] for r in good]), 1)
    r0 = good[0]
    return (lambda p: math.exp(a + b * math.log(p))), (lambda p: r0["t_mean"] * max(p / r0["p"], 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--fails", type=float, default=20)
    ap.add_argument("--cap", type=int, default=40)
    ap.add_argument("--min", type=int, default=2)
    a = ap.parse_args()
    pts = {"ssf": [r for r in json.load(open("results/fix/points.json")) if r["dec"] == "ssf"],
           "loc": json.load(open("results/fixa/points.json"))}
    plan, total = [], 0.0
    for kind, codes in TARGET[a.round].items():
        for code, ps in codes.items():
            fam = code[3:].split("_")[0]
            N = CODES[code]
            rows = [r for r in pts[kind] if r["family"] == fam and r["N"] == N]
            ler, tps = model(rows)
            dec = "ssf" if kind == "ssf" else DEC[fam]
            for p in ps:
                p = p / 100
                here = [r for r in rows if abs(r["p"] - p) < 1e-9 and r["dec"] == dec]
                have = sum(r["shots"] for r in here)
                spent = sum(r["secs"] + r["book"] for r in here)
                fails = sum(r["fail"] for r in here)
                rate = fails / have if fails else ler(p)            # measured where the point has failures
                tshot = spent / have if have else tps(p)
                need = max(a.fails / rate - have, 0.0)
                hours = need * tshot / 3600
                k = min(max(math.ceil(hours / SHARD_HOURS), a.min), a.cap)
                plan.append((code, p, dec, k, rate, hours, int(spent + k * SHARD_HOURS * 3600 + 1)))
                total += k * SHARD_HOURS
    first = {1: 500, 2: 600}.get(a.round, 800 + 200 * (a.round - 3))   # round 1: 500-539, round 2: 600-759
    lines = [f"{code} {p:g} {first + s} {dec} {cs}" for s in range(a.cap) for code, p, dec, k, _, _, cs in plan
             if s < k]
    out = f"della/fixlow/tasks/tasks_r{a.round}.txt"
    open(out, "w").write("\n".join(lines) + "\n")
    for code, p, dec, k, L, h, cs in plan:
        print(f"{code:12s} {dec:10s} p={100 * p:6.3f}%  rate {L:.1e}  {h:7.1f} core-h needed  -> {k} shards, "
              f"capsecs {cs}")
    print(f"{out}: {len(lines)} tasks, at most {total:.0f} core-hours")


if __name__ == "__main__":
    main()
