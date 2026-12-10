"""Publication figure of the fixed-code sweep (results/fix/points.json, from plot_scripts/ens_plot.py): 2 x 3 panels.
Rows: the (5,6) and (5,10) codes.  Columns: SSF, the local-inference BP decoder (failure rate against p, one curve per
code distance), and both against the distance at a fixed p (3% for (5,6), 1% for (5,10)).  Style of the threshold
figures of local-inference-machine (plot_scripts/plot_combined_toric.py there): Times, thick boxes and lines.
Points with at least 10 failures; bars: 68% Clopper-Pearson.  The (5,10) distances above n = 50 are the lightest
codewords found by a randomized search (upper bounds, which reproduced every known distance).

python -m plot_scripts.paper_fig results/fix/points.json results/fix/fig_paper      (writes .pdf and .png)
python -m plot_scripts.paper_fig results/fix/points.json results/fixa/points.json results/fixa/fig_paper --bp a
(several points files are pooled; --bp a: the Localinf decoder without the gain rule, t50R2r21a / t50R2r32a, from
della/fixa; --fams 56 or --fams 510: one row; --pfix 510=0.015: another fixed p for the third column; --allp: the
p panels from the lowest p sampled instead of PMIN)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import FixedLocator, NullFormatter

from plot_scripts.plot_thr import cp

DIST = {"56": {6100: 18, 24400: 34, 38125: 42, 54900: 50, 97600: 64, 152500: 78, 219600: 96},
        "510": {3125: 6, 12500: 10, 28125: 16, 50000: 20, 78125: 24, 112500: 32}}
# exact: (5,6) n <= 240 and (5,10) n = 50; the others are upper bounds from 90-minute randomized searches
# (scripts/distance.py, Della della/fix/distance.slurm, 2026-11-16: jobs/uli-fix/distances.jsonl)
PFIX = {"56": 0.03, "510": 0.01}
PMIN = {"56": 0.01, "510": 0.005}       # the p panels start here, as the manuscript figure (plot_scripts/paper_fig2.py)
                                        # does; the low-p tail of della/fixlow is drawn with --allp
ROW = {"56": "(5,6)", "510": "(5,10)"}
BP = {"56": "t50R2r21", "510": "t50R2r32"}
MARK = ["o", "s", "^", "D", "v", "P", "X"]
# threshold estimates (dashed lines), read from the data of 2026-11-16 16:30: the p up to which the largest codes are
# still ordered by size, before every size saturates (the log ratio of the failure rates of successive sizes, which
# is still negative at 4.25% for SSF (5,6), at 5% for Localinf (5,6), at 2% for SSF (5,10), at 3% for Localinf (5,10);
# the next p has every size at >= 98%).  Uncertain by about +-0.1-0.2%.
PTH = {("56", "ssf"): 0.043, ("56", "bp"): 0.051, ("510", "ssf"): 0.019, ("510", "bp"): 0.031,
       ("56", "bpa"): 0.051, ("510", "bpa"): 0.031}
# the always variant (della/fixa, final 2026-11-17 00:14), same rule: the three largest (5,6) codes are still ordered
# at 5% (0.76 > 0.65 > 0.54) and at 0.97-1.0 at 5.25%; the three largest (5,10) codes are ordered at 3%
# (0.89 > 0.86 > 0.76) and saturated at 3.25%.  On this 0.25% grid the crossing is where it was for the original
# decoder; the always variant is lower just below it.
RC = {"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
      "mathtext.fontset": "stix", "axes.linewidth": 2.4}
LINE = dict(linestyle="-", linewidth=3.1, markersize=7.5, markeredgewidth=1.7, capsize=4.2, elinewidth=2.2,
            capthick=2.0)
FS_LABEL, FS_TICK, FS_LEG, FS_HEAD = 16, 13, 12, 19


def XLAB(x):
    """10^k or m x 10^k in mathtext"""
    e = int(np.floor(np.log10(x) + 1e-9))
    m = round(x / 10.0 ** e)
    return rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times10^{{{e}}}$"


def style(ax, xlog):
    for sp in ax.spines.values():
        sp.set_linewidth(2.4)
    ax.tick_params(axis="both", which="major", width=1.9, length=6.0, labelsize=FS_TICK, direction="out")
    ax.tick_params(axis="both", which="minor", width=1.5, length=4.0, labelsize=FS_TICK - 2)
    ax.grid(True, axis="y", which="both", alpha=0.18, linewidth=0.7)
    if xlog:
        ax.grid(True, axis="x", which="both", alpha=0.18, linewidth=0.7)


def small_caps(ax, text, size, caps=True):
    """Title in small capitals above the axes: capitals at full size, lower-case letters as smaller capitals
    (caps=False: the text as it is, placed the same way)."""
    runs, cur, up = [], "", None
    for ch in text:
        u = ch.isupper() or not ch.isalpha()
        if up is None or u == up:
            cur += ch
        else:
            runs.append((cur, up))
            cur = ch
        up = u
    runs.append((cur, up))
    if not caps:
        runs = [(text, True)]
    boxes = [TextArea(r if u else r.upper(), textprops=dict(fontsize=size if u else 0.78 * size, family="serif"))
             for r, u in runs]
    ax.add_artist(AnchoredOffsetbox(loc="lower center", child=HPacker(children=boxes, align="baseline", pad=0, sep=0),
                                    bbox_to_anchor=(0.5, 1.03), bbox_transform=ax.transAxes, frameon=False,
                                    borderpad=0))


def curve(ax, R, color, marker, label):
    R = [r for r in R if r["fail"] >= 10]
    if not R:
        return
    x = np.array([r["x"] for r in R], dtype=float)
    k, n = np.array([r["fail"] for r in R]), np.array([r["shots"] for r in R])
    y = k / n
    ci = np.array([cp(int(a), int(b)) for a, b in zip(k, n)])
    ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], marker=marker, color=color, label=label, **LINE)


def main(srcs, out, suffix="", fams=("56", "510"), pfix=None, allp=False):
    rows = [r for src in srcs for r in json.load(open(src))]
    bp = {fam: name + suffix for fam, name in BP.items()}
    pfix = {**PFIX, **(pfix or {})}
    with plt.rc_context(RC):
        fig, axs = plt.subplots(len(fams), 3, figsize=(15.5, 4.8 * len(fams)), squeeze=False)
        for i, fam in enumerate(fams):
            Ns = sorted(DIST[fam])
            P = [r for r in rows if r["family"] == fam]
            lo = 1.0
            for j, (dec, cmap) in enumerate((("ssf", "Reds"), (bp[fam], "Blues"))):
                ax = axs[i][j]
                cm = plt.get_cmap(cmap)
                for k_, N in enumerate(Ns):
                    R = sorted(({**r, "x": r["p"]} for r in P if r["dec"] == dec and r["N"] == N
                                and (allp or r["p"] >= PMIN[fam] - 1e-12)), key=lambda r: r["x"])
                    curve(ax, R, cm(0.4 + 0.55 * k_ / (len(Ns) - 1)), MARK[k_], rf"$d={DIST[fam][N]}$")
                    good = [r["fail"] / r["shots"] for r in R if r["fail"] >= 10]
                    lo = min([lo] + good)
                ax.set_xscale("log")
                ax.set_yscale("log")
                pth = PTH[(fam, "ssf" if dec == "ssf" else "bp" + suffix)]
                if pth:
                    ax.axvline(pth, color="0.25", linestyle="--", linewidth=2.0, zorder=0)
                    ax.text(pth, 0.985, rf"$p_{{\mathrm{{th}}}} \approx {100 * pth:.1f}\%$ ",
                            transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=FS_LEG + 1, color="0.15")
                ax.set_xlabel(r"Physical error rate ($p$)", fontsize=FS_LABEL)
                ax.set_ylabel(r"Logical error rate ($p_L$)", fontsize=FS_LABEL)
                style(ax, True)
            for j in (0, 1):
                ax = axs[i][j]
                ax.set_ylim(lo / (2 if allp else 40), 8.0)     # a band above 1 for the threshold label (and from
                                                               # PMIN on, a decade below the curves for the legend)
                x0, x1 = ax.get_xlim()                         # labels: decades on a wide axis, else 1, 2, 5 x 10^k
                ms = (1,) if np.log10(x1 / x0) > 1.5 else (1, 2, 5)
                xt = [m * 10.0 ** e for e in range(-5, 0) for m in ms if x0 <= m * 10.0 ** e <= x1]
                ax.xaxis.set_major_locator(FixedLocator(xt))
                ax.set_xticklabels([XLAB(x) for x in xt])
                ax.xaxis.set_minor_formatter(NullFormatter())
                # legends in the empty corner: upper left on the full p range (the curves fall to the bottom left),
                # lower right from PMIN on (the curves start high at the left edge); a white, borderless background
                # hides the grid behind them
                leg = ax.legend(frameon=True, fontsize=FS_LEG, loc="upper left" if allp else "lower right", ncol=2,
                                handlelength=1.5 if allp else 1.1, columnspacing=0.8 if allp else 0.5, facecolor="white", edgecolor="none",
                                framealpha=1.0, borderpad=0.3)
                leg.set_zorder(5)
            ax = axs[i][2]
            p = pfix[fam]
            for dec, color, marker, label in (("ssf", plt.get_cmap("Reds")(0.8), "o", "SSF"),
                                              (bp[fam], plt.get_cmap("Blues")(0.85), "s", "Localinf")):
                R = sorted(({**r, "x": DIST[fam][r["N"]]} for r in P if r["dec"] == dec and abs(r["p"] - p) < 1e-9
                            and r["N"] in DIST[fam]), key=lambda r: r["x"])
                curve(ax, R, color, marker, label)
            ax.set_yscale("log")
            ax.set_xticks([DIST[fam][N] for N in Ns])
            ax.set_xlabel(r"Code distance ($d$)", fontsize=FS_LABEL)
            ax.set_ylabel(r"Logical error rate ($p_L$)", fontsize=FS_LABEL)
            style(ax, False)
            ax.legend(frameon=False, fontsize=FS_LEG, loc="lower left" if (fam == "510" and p >= 0.015) else "lower right",
                      title=rf"$p = {p:g}$", title_fontsize=FS_LEG)       # (5,10) at 1.5%: Localinf reaches the lower right
        for j, (t, caps) in enumerate((("SSF", True), ("Localinf", True), ("Comparison", False))):
            small_caps(axs[0][j], t, FS_HEAD, caps)
        if len(fams) > 1:                                      # row labels (one row: the caption names the family)
            fig.tight_layout(rect=(0.035, 0, 1, 0.97), h_pad=2.0, w_pad=2.2)
            for i, fam in enumerate(fams):
                bb = axs[i][0].get_position()
                fig.text(0.008, (bb.y0 + bb.y1) / 2, ROW[fam], rotation=90, va="center", ha="left", fontsize=FS_HEAD)
        else:
            fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.2)
        fig.savefig(out + ".pdf")
        fig.savefig(out + ".png", dpi=300)


if __name__ == "__main__":
    args = sys.argv[1:]
    sfx = ""
    if "--bp" in args:
        i = args.index("--bp")
        sfx = args[i + 1]
        del args[i:i + 2]
    fams, pf = ("56", "510"), {}
    if "--fams" in args:                                       # e.g. --fams 510 (one row)
        i = args.index("--fams")
        fams = tuple(args[i + 1].split(","))
        del args[i:i + 2]
    if "--pfix" in args:                                       # e.g. --pfix 510=0.015
        i = args.index("--pfix")
        pf = {k: float(v) for k, v in (x.split("=") for x in args[i + 1].split(","))}
        del args[i:i + 2]
    allp = "--allp" in args
    if allp:
        args.remove("--allp")
    main(args[:-1], args[-1], sfx, fams, pf, allp)
