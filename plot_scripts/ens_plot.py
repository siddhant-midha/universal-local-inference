"""Sweeps of scripts/ens_shard.py (ensembles of codes or one fixed code per size): aggregate the shards, draw, and for
ensembles test whether the codes differ.

python -m plot_scripts.ens_plot <shard dir> results/ens [--partial]
Writes results/ens/points.json (one row per family, n, p and decoder, pooled over shards and instances, with the
per-instance counts), results/ens/spread.json, and
  fig_ens_wer.png     failure rate against p, one panel per family and decoder, one curve per size (pooled over the
                      20 codes; 68% Clopper-Pearson; hollow triangles: 68% upper bound of a point with < 10 failures);
  fig_ens_time.png    decode time per shot divided by the number of qubits N, against N, at three error rates below
                      threshold (bookkeeping of the BP regions excluded);
  fig_ens_time_ler.png  decode time per qubit at a fixed failure rate (10% and 1%): for every size the p where its
                      failure rate crosses the target (log-linear interpolation between the drawn points around it) and
                      the time per qubit interpolated there; the label is that p;
  fig_ens_spread.png  (ensembles only) do the 20 codes differ?  For every point with enough failures: the dispersion
                      chi^2 / dof of the per-instance failure counts around the pooled rate, against the number of
                      failures, with its parametric-bootstrap p-value.
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

from plot_scripts.plot_thr import cp

FAIL = ("stall", "wrong", "budget")
KEYS = ("shots", "stall", "wrong", "budget", "secs", "secs2", "book", "runs", "rounds", "updates", "flips")
FAM = {"56": dict(label="(5,6)", rho=21, ps=(0.02, 0.03, 0.04)), "510": dict(label="(5,10)", rho=32, ps=(0.01, 0.015, 0.02))}
RAMP = ["#b9d7f3", "#86b6e8", "#5494da", "#2a78d6", "#17508f", "#0b2e5c"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "<"]
DEC = {"ssf": ("SSF", "#7a7a7a", "o")}
BPCOL = ("#2a78d6", "s")
MINFAIL = 10


def size_axes(ax, Ns):
    """log x axis labelled at the code sizes (in thousands of qubits), log y axis with plain numbers."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(Ns))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.3g}k"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def declabel(k):
    if k in DEC:
        return DEC[k][0]
    return f"BP, R = 2, sync, T <= 50, rho = {k.split('r')[-1]}, no certificate"


def aggregate(src):
    rows = {}
    for f in glob.glob(os.path.join(src, "*", "s*.json")):
        if not re.fullmatch(r"s\d+\.json", os.path.basename(f)):
            continue
        try:
            d = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        for k, x in d["dec"].items():
            key = (d["family"], d["n"], round(d["p"], 6), k)
            r = rows.setdefault(key, dict(family=d["family"], n=d["n"], N=d["N"], K=d["K"], p=round(d["p"], 6), dec=k,
                                          **dict.fromkeys(KEYS, 0), hist=None, inst={}, shards=0, running=0, cpus=set()))
            for kk in KEYS:
                r[kk] += x[kk]
            h = np.array(x["hist"])
            r["hist"] = h if r["hist"] is None else r["hist"] + h
            for i, xi in x["inst"].items():
                ri = r["inst"].setdefault(i, dict(shots=0, fails=0, secs=0.0))
                for kk in ri:
                    ri[kk] += xi[kk]
            r["shards"] += 1
            r["running"] += not x["stopped"]
            r["cpus"].update(h_["cpu"] for h_ in d.get("hosts", []))
    out = sorted(rows.values(), key=lambda r: (r["family"], r["n"], r["p"], r["dec"]))
    for r in out:
        r["fail"] = sum(r[k] for k in FAIL)
        r["hist"] = r["hist"].tolist()
        r["cpus"] = sorted(r["cpus"])
        r["t_mean"] = r["secs"] / max(r["shots"], 1)
    return out


def dispersion(r, nboot=2000, seed=1):
    """chi^2 of the per-instance failure counts around the pooled rate, its degrees of freedom, and the
    parametric-bootstrap p-value (binomial counts with the pooled rate and the same shots per instance)."""
    n = np.array([x["shots"] for x in r["inst"].values() if x["shots"] > 0], dtype=float)
    f = np.array([x["fails"] for x in r["inst"].values() if x["shots"] > 0], dtype=float)
    ph = f.sum() / n.sum()
    if len(n) < 2 or ph <= 0 or ph >= 1:
        return None
    chi2 = lambda ff: float((((ff - n * ph) ** 2) / (n * ph * (1 - ph))).sum())
    c = chi2(f)
    rng = np.random.default_rng(seed)
    sims = np.array([chi2(rng.binomial(n.astype(int), ph)) for _ in range(nboot)])
    return dict(chi2=c, dof=len(n) - 1, ratio=c / (len(n) - 1), pval=float((sims >= c).mean()), fails=int(f.sum()),
                instances=len(n), worst=sorted(((int(k), x["fails"], x["shots"]) for k, x in r["inst"].items()),
                                               key=lambda t: -t[1] / max(t[2], 1))[:3])


def main(src, out, partial):
    os.makedirs(out, exist_ok=True)
    rows = aggregate(src)
    json.dump(rows, open(os.path.join(out, "points.json"), "w"), indent=1)
    note = "  [PARTIAL: jobs still running]" if partial else ""
    fams = [f for f in FAM if any(r["family"] == f for r in rows)]
    ens = any(len(r["inst"]) > 1 for r in rows)
    pooled = "20 codes pooled" if ens else "one code per size"
    precomp = all(r["book"] == 0 for r in rows if r["dec"] != "ssf")
    decs = {f: sorted({r["dec"] for r in rows if r["family"] == f}, key=lambda k: (k != "ssf", k)) for f in fams}

    # failure rate against p
    fig, axs = plt.subplots(len(fams), 2, figsize=(7.2, 3.0 * len(fams) + 0.4), squeeze=False)
    for row, f in zip(axs, fams):
        ns = sorted({r["n"] for r in rows if r["family"] == f})
        for ax, k in zip(row, decs[f]):
            for j, n in enumerate(ns):
                R = sorted((r for r in rows if r["family"] == f and r["n"] == n and r["dec"] == k and r["shots"] > 0),
                           key=lambda r: r["p"])
                if not R:
                    continue
                x = np.array([100 * r["p"] for r in R])
                kk, nn = np.array([r["fail"] for r in R]), np.array([r["shots"] for r in R])
                ci = np.array([cp(int(a), int(b)) for a, b in zip(kk, nn)])
                good = kk >= MINFAIL
                y = np.where(good, kk / nn, np.nan)
                N = R[0]["N"]
                ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=plt.get_cmap('Blues')(0.3 + 0.65 * j / max(len(ns) - 1, 1)), marker=MARK[j], ms=3, lw=1.1,
                            label=f"N = {N}")
                ax.scatter(x[~good], ci[~good, 1], facecolors="none", edgecolors=plt.get_cmap('Blues')(0.3 + 0.65 * j / max(len(ns) - 1, 1)), marker="v", s=14, lw=0.8)
            ax.set_yscale("log")
            ax.set_ylim(1e-6, 1.6)
            ax.set_title(f"{FAM[f]['label']}: {declabel(k)}", fontsize=6.8)
            ax.set_xlabel("p (%)", fontsize=7.5)
            ax.grid(alpha=0.3, lw=0.5)
            ax.tick_params(labelsize=7)
        row[0].set_ylabel(f"failure rate ({pooled})", fontsize=7.5)
        h, l = row[0].get_legend_handles_labels()
        row[1].legend(h, l, fontsize=6, frameon=False, loc="lower right")
    fig.suptitle(("Ensembles of 20 random hypergraph product codes per size" if ens else
                  "Random hypergraph product codes, one per size") + ", i.i.d. Z errors, SSF and BP on the same errors" + note + "\n68% Clopper-Pearson; drawn: >= 10 failures; hollow triangles: upper bound "
                 "of a point with fewer", fontsize=6.8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "fig_ens_wer.png"), dpi=300)
    plt.close(fig)

    # decode time per qubit against N
    fig, axs = plt.subplots(1, len(fams), figsize=(7.2, 3.9), squeeze=False)
    pc = ["#1baf7a", "#eda100", "#eb6834"]
    for ax, f in zip(axs[0], fams):
        for k in decs[f]:
            for c, p in zip(pc, FAM[f]["ps"]):
                R = sorted((r for r in rows if r["family"] == f and r["dec"] == k and abs(r["p"] - p) < 1e-9
                            and r["shots"] > 0), key=lambda r: r["N"])
                if not R:
                    continue
                x = np.array([r["N"] for r in R])
                m = np.array([r["secs"] / r["shots"] for r in R])
                sd = np.array([np.sqrt(max(r["secs2"] / r["shots"] - (r["secs"] / r["shots"]) ** 2, 0) / r["shots"])
                               for r in R])
                ax.errorbar(x, 1e6 * m / x, yerr=1e6 * sd / x, color=c, marker="o" if k == "ssf" else "s",
                            ls="--" if k == "ssf" else "-", ms=3.5, lw=1.1,
                            label=f"{'SSF' if k == 'ssf' else 'BP'}, p = {100 * p:g}%")
        size_axes(ax, sorted({r["N"] for r in rows if r["family"] == f}))
        ax.set_xlabel("number of qubits N", fontsize=7.5)
        ax.set_title(FAM[f]["label"], fontsize=7.5)
        ax.grid(alpha=0.3, lw=0.5)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axs[0][0].set_ylabel("decode time per shot / N  (microseconds)", fontsize=7.5)
    fig.suptitle("Decode time per qubit (one core, AMD Genoa; " + ("BP regions precomputed" if precomp else
                 "BP region bookkeeping excluded") + ")" + note +
                 "\nmean over shots +- standard error; flat = time linear in N", fontsize=6.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "fig_ens_time.png"), dpi=300)
    plt.close(fig)

    # decode time per qubit at a fixed failure rate
    fig, axs = plt.subplots(1, len(fams), figsize=(7.2, 3.9), squeeze=False)
    tcol = {0.1: "#eb6834", 0.01: "#2a78d6"}
    for ax, f in zip(axs[0], fams):
        for k in decs[f]:
            for W_ in (0.1, 0.01):
                xs, ys, labs = [], [], []
                for n in sorted({r["n"] for r in rows if r["family"] == f}):
                    R = sorted((r for r in rows if r["family"] == f and r["n"] == n and r["dec"] == k
                                and r["fail"] >= MINFAIL and r["fail"] < r["shots"]), key=lambda r: r["p"])
                    for r0, r1 in zip(R[:-1], R[1:]):
                        w0, w1 = r0["fail"] / r0["shots"], r1["fail"] / r1["shots"]
                        if w0 <= W_ <= w1 and w1 > w0:
                            t = (np.log(W_) - np.log(w0)) / (np.log(w1) - np.log(w0))
                            ps = r0["p"] + t * (r1["p"] - r0["p"])
                            q0, q1 = r0["secs"] / r0["shots"] / r0["N"], r1["secs"] / r1["shots"] / r1["N"]
                            xs.append(r0["N"])
                            ys.append(1e6 * np.exp(np.log(q0) + t * (np.log(q1) - np.log(q0))))
                            labs.append(f"{100 * ps:.2f}%")
                            break
                if xs:
                    ax.plot(xs, ys, color=tcol[W_], marker="o" if k == "ssf" else "s", ls="--" if k == "ssf" else "-",
                            ms=3.5, lw=1.1, label=f"{'SSF' if k == 'ssf' else 'BP'}, failure rate {W_:g}")
                    for x_, y_, l_ in zip(xs, ys, labs):
                        ax.annotate(l_, (x_, y_), textcoords="offset points", xytext=(3, 3), fontsize=5.5, color=tcol[W_])
        size_axes(ax, sorted({r["N"] for r in rows if r["family"] == f}))
        ax.set_xlabel("number of qubits N", fontsize=7.5)
        ax.set_title(FAM[f]["label"], fontsize=7.5)
        ax.grid(alpha=0.3, lw=0.5)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axs[0][0].set_ylabel("decode time per shot / N at that failure rate (us)", fontsize=7.5)
    fig.suptitle("Decode time per qubit at a fixed failure rate; label = the p where the size reaches it" + note +
                 "\n(log-linear interpolation between the measured points around the target)", fontsize=6.8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig_ens_time_ler.png"), dpi=300)
    plt.close(fig)

    # spread over the codes
    spread = []
    for r in rows:
        if r["fail"] >= 20 and r["fail"] < r["shots"]:
            d = dispersion(r)
            if d:
                spread.append(dict(family=r["family"], n=r["n"], p=r["p"], dec=r["dec"], **d))
    json.dump(spread, open(os.path.join(out, "spread.json"), "w"), indent=1)
    fig, axs = plt.subplots(1, len(fams), figsize=(7.2, 3.0), squeeze=False)
    if not ens:
        plt.close(fig)
        fams_spread = []
    else:
        fams_spread = fams
    for ax, f in zip(axs[0], fams_spread):
        for k in decs[f]:
            S = [s for s in spread if s["family"] == f and s["dec"] == k]
            if not S:
                continue
            col, mk = (DEC[k][1], DEC[k][2]) if k in DEC else BPCOL
            x = np.array([s["fails"] for s in S])
            y = np.array([s["ratio"] for s in S])
            sig = np.array([s["pval"] < 0.01 for s in S])
            ax.scatter(x[~sig], y[~sig], color=col, marker=mk, s=12, label=f"{'SSF' if k == 'ssf' else 'BP'}")
            ax.scatter(x[sig], y[sig], facecolors="none", edgecolors="#d0342c", marker=mk, s=30, lw=1.0,
                       label=f"{'SSF' if k == 'ssf' else 'BP'}, p-value < 0.01")
        ax.axhline(1, color="k", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("failures at the point (pooled)", fontsize=7.5)
        ax.set_title(FAM[f]["label"], fontsize=7.5)
        ax.grid(alpha=0.3, lw=0.5)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)
    axs[0][0].set_ylabel("chi^2 / dof of the 20 per-code counts", fontsize=7.5)
    fig.suptitle("Do the 20 codes of a size differ?  1 = only binomial noise; red rings: significant at 1% "
                 "(parametric bootstrap)" + note, fontsize=6.8)
    if ens:
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(os.path.join(out, "fig_ens_spread.png"), dpi=300)
        plt.close(fig)

    for f in fams:
        print(FAM[f]["label"])
        for n in sorted({r["n"] for r in rows if r["family"] == f}):
            for p in sorted({r["p"] for r in rows if r["family"] == f and r["n"] == n}):
                cells = [f"{r['dec']} {r['fail']}/{r['shots']}" + ("*" if r["running"] else "") +
                         f" [{r['secs'] / max(r['shots'], 1):.2f}s]"
                         for r in rows if r["family"] == f and r["n"] == n and r["p"] == p]
                print(f"  n={n} p={100 * p:5.2f}%: " + ";  ".join(cells))
    sig = [s for s in spread if s["pval"] < 0.01]
    print(f"spread: {len(spread)} points tested, {len(sig)} with p-value < 0.01" +
          ("".join(f"\n  {s['family']} n={s['n']} p={100 * s['p']:g}% {s['dec']}: chi2/dof {s['ratio']:.2f}, worst "
                   f"instances {s['worst']}" for s in sig)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--partial" in sys.argv)
