"""Contraction of each PDE over a chunk, from results/contraction/<data>.json: (a) fraction of expanding directions,
(b) growth rate of the most-expanded direction, (c) full singular spectrum of the 8-frame chunk map.

  python experiments/error_dynamics/plot_contraction.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, SEQ, INK2, style

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})
GROUPS = [("heat_nu0.02", "heat", CAT[1], "-"),
          ("burgers", "Burgers", CAT[3], "-"),
          ("ks22", "KS, L = 22", CAT[7], "-"), ("ks64", "KS, L = 64", CAT[7], "--"),
          ("ks_nu0.1", "KS, MemNO setup", CAT[7], ":"),
          ("kdvb_nu0", "KdV (ν = 0)", SEQ[6], "-"), ("kdvb_nu0.001", "KdV–Burgers ν = 0.001", SEQ[4], "-"),
          ("kdvb_nu0.003", "KdV–Burgers ν = 0.003", SEQ[3], "-"), ("kdvb_nu0.01", "KdV–Burgers ν = 0.01", SEQ[2], "-"),
          ("kdvb_nu0.03", "KdV–Burgers ν = 0.03", SEQ[1], "-"), ("kdvb_nu0.1", "KdV–Burgers ν = 0.1", SEQ[0], ":")]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7))
    for name, label, col, ls in GROUPS:
        f = f"experiments/error_dynamics/results/contraction/{name}.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        taus = [int(k) * d["dt"] for k in d["log_kappa"]]
        ndirs = d.get("n_dirs") or (len(d["log_sv_median"]["1"]) if "log_sv_median" in d else None)
        if ndirs is None:
            ndirs = {"heat_nu0.02": 63, "ks22": 63, "ks64": 127, "burgers": 511, "ks_nu0.1": 255}.get(name, 63)
        frac = [d["n_expanding"][k]["median"] / ndirs for k in d["n_expanding"]]
        axes[0].plot(taus, frac, ls, marker="o", ms=3, lw=1.6, color=col, label=label)
        axes[1].plot(taus, [d["log_kappa"][k]["median"] / (int(k) * d["dt"]) for k in d["log_kappa"]], ls, marker="o",
                     ms=3, lw=1.6, color=col, label=label)
        if "log_sv_median" in d:
            lsv = np.array(d["log_sv_median"]["8"]) / (8 * d["dt"])
            axes[2].plot(np.arange(len(lsv)) / len(lsv), lsv, ls, lw=1.6, color=col)
    ax = axes[0]
    ax.set_xscale("log"); ax.set_ylim(-0.02, 0.55)
    ax.set_xlabel("chunk duration (time units)")
    ax.set_ylabel("fraction of directions the\ntrue chunk map expands")
    ax.set_title("(a) How many directions expand", loc="left")
    ax = axes[1]
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    ax.text(0.98, -0.02, "below the dashed line: contractive", ha="right", va="top", fontsize=6.8, color=INK2,
            transform=ax.get_yaxis_transform())
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(-0.08, 4)
    ax.set_yticks([-0.05, 0, 0.05, 0.1, 0.5, 1, 2]); ax.set_yticklabels(["-0.05", "0", "0.05", "0.1", "0.5", "1", "2"])
    ax.set_xlabel("chunk duration (time units)")
    ax.set_ylabel("growth rate of the most-expanded\ndirection (per time unit)")
    ax.set_title("(b) How fast the worst direction grows", loc="left")
    ax = axes[2]
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(-60, 4)
    ax.set_yticks([-50, -10, -1, -0.1, 0, 0.1, 1]); ax.set_yticklabels(["-50", "-10", "-1", "-0.1", "0", "0.1", "1"])
    ax.set_xlabel("direction, sorted from most to least expanded\n(fraction of all directions)")
    ax.set_ylabel("growth rate per time unit")
    ax.set_title("(c) All directions, 8-frame chunk", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    for ax in axes:
        style(ax)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig("experiments/error_dynamics/figures/contraction.png", dpi=300)
    print("saved experiments/error_dynamics/figures/contraction.png")


if __name__ == "__main__":
    main()
