"""The Della sweep della/hyp on the {5,3,3,5} hyperbolic codes: Localinf (t50R2r21a, thick solid) and the BP decoder of
Breuckmann-Londe (blbp, dashed) on the same shots.  Pools the shard files of every (code, p) point; writes
<out>.png (failure rate against p, linear and log y, 68% Clopper-Pearson bars, zero failures as triangles at the
upper limit), <out>_points.json and <out>_summary.txt (counts by kind and the paired counts).

python -m plot_scripts.hyp_sweep $ULI_LOCAL/uli-hyp/out results/hyp/sweep [--final]
"""
import glob
import json
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_scripts.plot_thr import cp

COL = {9792: "#2a78d6", 19584: "#eb6834", 90000: "#1baf7a"}
MARK = {9792: "o", 19584: "s", 90000: "D"}
DEC = {"t50R2r21a": ("Localinf", "-", 3.2, True), "blbp": ("BP of the paper", "--", 1.8, False)}


def collect(src):
    pts = defaultdict(lambda: dict(dec=defaultdict(lambda: defaultdict(float)), joint=defaultdict(int), order=None))
    for f in glob.glob(os.path.join(src, "*", "s*.json")):
        try:
            st = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        P = pts[(st["N"], st["p"])]
        for k, x in st["dec"].items():
            for key in ("shots", "secs", "stall", "wrong", "budget"):
                P["dec"][k][key] += x[key]
        if "joint" in st:
            P["order"] = st["joint_order"]
            for pat, n in st["joint"].items():
                P["joint"][pat] += n
    return pts


def main(src, out, status="PARTIAL"):
    pts = collect(src)
    rows, lines = [], []
    for (N, p), P in sorted(pts.items()):
        for k, x in P["dec"].items():
            fail = int(x["stall"] + x["wrong"] + x["budget"])
            rows.append(dict(N=N, p=p, dec=k, shots=int(x["shots"]), fail=fail, wrong=int(x["wrong"]), stall=int(x["stall"]),
                             budget=int(x["budget"]), t_mean=x["secs"] / max(x["shots"], 1)))
        d = {r["dec"]: r for r in rows if r["N"] == N and r["p"] == p}
        lines.append(f"n={N:>6} p={100 * p:5.2f}%  " + "  ".join(
            f"{k}: {d[k]['fail']}/{d[k]['shots']} (wrong {d[k]['wrong']}, stall {d[k]['stall']}, budget {d[k]['budget']}, "
            f"{d[k]['t_mean']:.2f} s)" for k in DEC if k in d) + f"  joint[{','.join(P['order'] or [])}] {dict(sorted(P['joint'].items()))}")
    json.dump(rows, open(out + "_points.json", "w"), indent=0)
    open(out + "_summary.txt", "w").write("\n".join(lines) + "\n")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    for N in sorted({r["N"] for r in rows}):
        for k, (name, ls, lw, filled) in DEC.items():
            R = sorted((r for r in rows if r["N"] == N and r["dec"] == k and r["shots"]), key=lambda r: r["p"])
            if not R:
                continue
            p = np.array([r["p"] for r in R])
            y = np.array([r["fail"] / r["shots"] for r in R])
            ci = np.array([cp(r["fail"], r["shots"]) for r in R])
            for ax, log in zip(axs, (False, True)):
                pos = y > 0 if log else np.ones(len(y), bool)
                ax.errorbar(100 * p[pos], y[pos], yerr=[y[pos] - ci[pos, 0], ci[pos, 1] - y[pos]], color=COL.get(N),
                            marker=MARK.get(N, "o"), markerfacecolor=COL.get(N) if filled else "white", linestyle=ls,
                            linewidth=lw, markersize=7 if filled else 6, capsize=3, elinewidth=1.3,
                            label=f"n = {N}: {name}")
                if log and (~pos).any():
                    ax.plot(100 * p[~pos], ci[~pos, 1], "v", color=COL.get(N),
                            markerfacecolor=COL.get(N) if filled else "white")
    for ax, log in zip(axs, (False, True)):
        ax.set_xlabel("Physical error rate p (%)")
        ax.set_ylabel("Failure rate")
        if log:
            ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
    axs[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("{5,3,3,5} hyperbolic codes (arXiv:2001.03568), Z errors, perfect syndrome; Della sweep della/hyp, the "
                 f"two decoders on the same shots.\n{status}, pulled {time.strftime('%Y-%m-%d %H:%M')}; triangles: no "
                 "failure (68% upper limit)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out + ".png", dpi=150)
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(["final"] if "--final" in sys.argv else []))
