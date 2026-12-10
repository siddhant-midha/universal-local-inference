"""Publication figure for the {5,3,3,5} hyperbolic codes (della/hyp), in the style of plot_scripts/paper_fig.py: one
panel per code (n = 9792, 19584, 90000), each with the BP decoder of Breuckmann-Londe (blbp, red) and Localinf
(t50R2r21a, blue), failure rate against p, on a shared y axis.  Same shots for the two decoders; points with at least
10 failures; bars: 68% Clopper-Pearson.  The distances in the titles are upper bounds: the lightest logical operators
found by reducing the decoders' logical errors (scripts/hyp_logicals.py, results/hyp/logicals.json).

python -m plot_scripts.hyp_pub results/hyp/sweep_points.json results/hyp/fig_pub       (writes .pdf and .png)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from plot_scripts.paper_fig import FS_HEAD, FS_LABEL, FS_LEG, RC, curve, style

DIST = {9792: 6, 19584: 12, 90000: 12}                 # upper bounds (scripts/hyp_logicals.py)
CODES = [9792, 19584, 90000]                           # one panel each
DEC = [("blbp", plt.get_cmap("Reds")(0.8), "o", "BP"), ("t50R2r21a", plt.get_cmap("Blues")(0.85), "s", "Localinf")]
XT = [0.005, 0.01, 0.02, 0.05]
XL = {0.005: r"$5\times10^{-3}$", 0.01: r"$10^{-2}$", 0.02: r"$2\times10^{-2}$", 0.05: r"$5\times10^{-2}$"}


def main(src, out):
    rows = json.load(open(src))
    with plt.rc_context(RC):
        fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
        lo = 1.0
        for ax, N in zip(axs, CODES):
            for dec, color, marker, label in DEC:
                R = sorted(({**r, "x": r["p"]} for r in rows if r["dec"] == dec and r["N"] == N), key=lambda r: r["x"])
                curve(ax, R, color, marker, label)
                lo = min([lo] + [r["fail"] / r["shots"] for r in R if r["fail"] >= 10])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(XT)
            ax.set_xticklabels([XL[x] for x in XT])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(r"Physical error rate ($p$)", fontsize=FS_LABEL)
            ax.set_title(rf"$n = {N:,}$".replace(",", r"\,") + rf", $d \leq {DIST[N]}$", fontsize=FS_HEAD - 2, pad=10)
            style(ax, True)
        axs[0].set_ylim(lo / 2, 1.6)
        axs[0].set_ylabel(r"Logical error rate ($p_L$)", fontsize=FS_LABEL)
        leg = axs[0].legend(frameon=True, fontsize=FS_LEG, loc="lower right", handlelength=1.5, facecolor="white",
                            edgecolor="none", framealpha=1.0, borderpad=0.3)
        leg.set_zorder(5)
        fig.tight_layout(w_pad=1.8)
        fig.savefig(out + ".pdf")
        fig.savefig(out + ".png", dpi=300)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
