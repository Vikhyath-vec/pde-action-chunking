"""Measured rollout error vs chunk length next to the chunk law and its two limits, for four PDEs.

  python experiments/chunk_law/plot.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, style

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5})
PANELS = [("kdvb_nu0", "45", "(a) KdV, t = 4.5"), ("kdvb_nu0.03", "45", "(b) KdV–Burgers ν = 0.03, t = 4.5"),
          ("ks22", "49", "(c) KS, L = 22, t = 12.25"), ("heat_nu0.02", "45", "(d) Heat, t = 4.5")]
LINES = [("meas", "measured rollout error", INK, "o-"), ("law", "law: per-call errors carried by the true PDE", CAT[0], "s--"),
         ("no_damping", "same, errors never decay", CAT[1], "^:"), ("no_memory", "same, only the current call's error", CAT[7], "v-.")]


def main():
    r = json.load(open("experiments/chunk_law/results/law.json"))
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.2))
    for ax, (data, N, title) in zip(axes, PANELS):
        v = r[data][N]
        cs = [int(c) for c in v["cs"]]
        for key, label, col, fmt in LINES:
            ax.plot(cs, [v["raw"][str(c)][key] for c in cs], fmt, color=col, lw=1.5, ms=3.5, label=label)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(cs); ax.set_xticklabels([str(c) for c in cs])
        ax.set_xlabel("frames predicted per model call"); ax.set_title(title, loc="left")
        style(ax)
    axes[0].set_ylabel("rollout error (relative)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("experiments/chunk_law/figures/law.png", dpi=300)
    print("saved experiments/chunk_law/figures/law.png")


if __name__ == "__main__":
    main()
