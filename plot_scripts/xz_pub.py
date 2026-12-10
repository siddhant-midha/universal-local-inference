"""Figures for the families decoded with both error types (scripts/xz_shard.py), in the style of plot_scripts/hyp_pub.py:
one panel per code, each with Localinf (blue), BP min-sum (red), BP product-sum (purple) and BP-OSD (green), failure
rate against p (X and Z errors of rate p; a shot fails if either sector fails), on a shared y axis.  Same shots for all
decoders; points with at least 10 failures; bars: 68% Clopper-Pearson.
  mitten  n = 630, 780, 975, Localinf t50R2a; distances: the upper bounds listed with the codes (a7b/yarn)
  bb      n = 144, 288 (Bravyi et al.), Localinf t100R9r9a (whole graph, rho = 9); exact distances
  gb      n = 900 (Panteleev-Kalachev) and 1800 (same construction, scripts/gb_codes.py), Localinf t100R9r9a;
          points with fewer than 10 failures are drawn as open triangles at the 68% upper limit

python -m plot_scripts.xz_pub mitten results/mitten/sweep_points.json results/mitten/fig_pub     (writes .pdf and .png)
python -m plot_scripts.xz_pub bb results/bb/sweep_points.json results/bb/fig_pub
python -m plot_scripts.xz_pub gb results/gb/sweep_points.json results/gb/fig_pub
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from plot_scripts.paper_fig import FS_HEAD, FS_LABEL, FS_LEG, RC, cp, curve, style

FAM = {   # n: (k, distance, distance is an upper bound); Localinf variant; x ticks
    "mitten": dict(codes={630: (126, 20, True), 780: (156, 22, True), 975: (195, 24, True)}, li="t50R2a",
                   xt=[0.01, 0.02, 0.03, 0.05]),
    "bb": dict(codes={144: (12, 12, False), 288: (12, 18, False)}, li="t100R9r9a", xt=[0.005, 0.01, 0.02, 0.03, 0.05]),
    "gb": dict(codes={900: (50, 15, False), 1800: (50, None, False)}, li="t100R9r9a", xt=[0.01, 0.02, 0.03, 0.05],
               limits=True),
}
OTHERS = [("bp_ms", plt.get_cmap("Reds")(0.75), "o", "BP min-sum"), ("bp_ps", plt.get_cmap("Purples")(0.75), "^", "BP product-sum"),
          ("bposd", plt.get_cmap("Greens")(0.7), "D", "BP-OSD")]
XL = {0.005: r"$5\times10^{-3}$", 0.01: r"$10^{-2}$", 0.02: r"$2\times10^{-2}$", 0.03: r"$3\times10^{-2}$",
      0.05: r"$5\times10^{-2}$"}


def main(fam, src, out):
    F = FAM[fam]
    rows = json.load(open(src))
    dec_list = [(F["li"], plt.get_cmap("Blues")(0.85), "s", "Localinf")] + OTHERS
    with plt.rc_context(RC):
        nc = len(F["codes"])
        fig, axs = plt.subplots(1, nc, figsize=({3: 15.5}.get(nc, 5.4 * nc), 4.9), sharey=True)
        lo = 1.0
        for ax, (N, (k, d, ub)) in zip(axs, F["codes"].items()):
            for dec, color, marker, label in dec_list:
                R = sorted(({**r, "x": r["p"]} for r in rows if r["dec"] == dec and r["N"] == N), key=lambda r: r["x"])
                curve(ax, R, color, marker, label)
                lo = min([lo] + [r["fail"] / r["shots"] for r in R if r["fail"] >= 10])
                if F.get("limits"):
                    for r in R:
                        if r["fail"] < 10:
                            hi = cp(int(r["fail"]), int(r["shots"]))[1]
                            ax.plot([r["x"]], [hi], "v", mfc="none", color=color, ms=9, mew=1.6, zorder=4)
                            lo = min(lo, hi)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(F["xt"])
            ax.set_xticklabels([XL[x] for x in F["xt"]])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(r"Physical error rate ($p$)", fontsize=FS_LABEL)
            le = r"\leq " if ub else ""
            title = rf"$[[{N}, {k}, {le}{d}]]$" if d is not None else rf"$[[{N}, {k}]]$"
            ax.set_title(title, fontsize=FS_HEAD - 2, pad=10)
            style(ax, True)
        axs[0].set_ylim(lo / 2, 1.6)
        axs[0].set_ylabel(r"Logical error rate ($p_L$)", fontsize=FS_LABEL)
        if F.get("limits"):
            axs[0].plot([], [], "v", mfc="none", color="0.35", ms=9, mew=1.6, ls="none", label="< 10 failures (68% limit)")
        leg = axs[0].legend(frameon=True, fontsize=FS_LEG, loc="lower right", handlelength=1.5, facecolor="white",
                            edgecolor="none", framealpha=1.0, borderpad=0.3)
        leg.set_zorder(5)
        fig.tight_layout(w_pad=1.8)
        fig.savefig(out + ".pdf")
        fig.savefig(out + ".png", dpi=300)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
