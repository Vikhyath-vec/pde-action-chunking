"""Error ratio vs chunk length in 1D and 2D at scale, and the per-frame rule against the measured ratio.
Reads ks_scale/results/width_grid.json and ns_scale/results/width_grid.json.

  python experiments/ks_scale/plot.py"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
                     "lines.linewidth": 2, "lines.markersize": 6})
W1D, W2D = json.load(open("experiments/ks_scale/results/width_grid.json")), json.load(open("experiments/ns_scale/results/width_grid.json"))
M = lambda rs, k: float(np.mean([r[k] for r in rs]))


def ticks(ax, xs, ys):
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_yticks(ys); ax.set_yticklabels([f"{y:g}" for y in ys]); ax.minorticks_off()
    ax.axhline(1, color=INK2, lw=1, ls="--", zorder=1)
    style(ax)


def plot_1d():
    cs = (1, 2, 4, 8, 16)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, res, ys, ylim in ((axs[0], 32, [0.5, 0.7, 1], (0.45, 1.25)), (axs[1], 128, [1, 3, 10, 30], (0.55, 120))):
        for h, col, mk in ((128, CAT[0], "o"), (64, CAT[1], "s")):
            rows = W1D[f"w{h}_r{res}"]
            one = M(rows["1"], "end")
            y = [M(rows[str(c)], "end") / one for c in cs]
            lo = [min(r["end"] for r in rows[str(c)]) / one for c in cs]
            hi = [max(r["end"] for r in rows[str(c)]) / one for c in cs]
            ax.errorbar(cs, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=col, marker=mk, capsize=3,
                        markeredgecolor="white", markeredgewidth=1, label=f"width {h}")
        ticks(ax, cs, ys); ax.set_ylim(ylim)
        ax.set_title(f"{res} grid points" + (" (coarse)" if res == 32 else " (fine)"), color=INK)
        ax.set_xlabel("frames predicted per call")
    axs[0].set_ylabel("error at t = 2.5\nrelative to one frame per call")
    axs[0].text(1.05, 1.03, "one frame per call", color=INK2, fontsize=8, va="bottom")
    axs[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig("experiments/ks_scale/figures/width_grid_ratio.png", dpi=300); plt.close(fig)


def plot_2d():
    cs = (1, 2, 8)
    series = [(64, 64, CAT[0], "o", "-"), (64, 32, CAT[1], "s", "-"), (32, 64, CAT[2], "^", "--"), (32, 32, CAT[3], "D", "--")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    for ax, nu, name in ((axs[0], "1e-3", "viscosity 1e-3"), (axs[1], "1e-5", "viscosity 1e-5")):
        for res, h, col, mk, ls in series:
            rows = W2D[f"nu{nu}_r{res}_w{h}"]
            ax.plot(cs, [rows[str(c)]["avg"] / rows["1"]["avg"] for c in cs], color=col, marker=mk, ls=ls,
                    markeredgecolor="white", markeredgewidth=1, label=f"{res} x {res} grid, width {h}")
        ticks(ax, cs, [0.7, 1, 1.4]); ax.set_ylim(0.6, 1.9)
        ax.set_title(name, color=INK); ax.set_xlabel("frames predicted per call")
    axs[0].set_ylabel("time-averaged error\nrelative to one frame per call")
    hs, ls_ = axs[0].get_legend_handles_labels()
    fig.legend(hs, ls_, frameon=False, loc="lower center", ncol=2, handlelength=2.6, columnspacing=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig("experiments/ns_scale/figures/width_grid_ratio.png", dpi=300); plt.close(fig)


def rule():
    p1, p2 = [], []
    for rows in W1D.values():
        e1, a1 = M(rows["1"], "eps"), M(rows["1"], "end")
        p1 += [(M(rows[c], "eps") / e1 / int(c), M(rows[c], "end") / a1) for c in ("2", "4", "8", "16")]
    for rows in W2D.values():
        p2 += [(rows[c]["eps"] / rows["1"]["eps"] / int(c), rows[c]["avg"] / rows["1"]["avg"]) for c in ("2", "8")]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    lim = (0.1, 80)
    ax.fill_between([lim[0], 1], lim[0], 1, color=INK2, alpha=0.07, lw=0)
    ax.fill_between([1, lim[1]], 1, lim[1], color=INK2, alpha=0.07, lw=0)
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.axhline(1, color=INK2, lw=0.8); ax.axvline(1, color=INK2, lw=0.8)
    for pts, col, mk, name in ((p1, CAT[0], "o", "1D (KS)"), (p2, CAT[1], "^", "2D (Navier-Stokes)")):
        x, y = zip(*pts)
        ax.scatter(x, y, s=42, color=col, marker=mk, label=name, zorder=3, edgecolor="white", linewidth=1)
    ax.text(0.115, 60, "rule says help,\nrollouts say hurt", color=INK2, fontsize=8, va="top")
    ax.text(1.15, 0.115, "rule says hurt,\nrollouts say help", color=INK2, fontsize=8, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    for f in (ax.set_xticks, ax.set_yticks): f([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"]); ax.set_yticklabels(["0.1", "1", "10"]); ax.minorticks_off()
    ax.set_xlabel("predicted by the per-frame rule")
    ax.set_ylabel("measured rollout error / one-step")
    ax.legend(frameon=False, loc="center right", handletextpad=0.3)
    style(ax); fig.tight_layout(); fig.savefig("experiments/ks_scale/figures/chunk_rule.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    plot_1d()
    plot_2d()
    rule()
