"""Rollout error against training steps for every setting trained at more than one budget. Lines are seed means,
dots single seeds. KS (L = 22) drops seeds that diverged.

  python experiments/training_budget/plot.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, style
from training_budget.scores import group

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5})

TAGS = {4000: "", 16000: "_long", 32000: "_b32k", 64000: "_b64k", 256000: "_b256k"}
CONF = {
    "one-step": dict(color=INK, marker="o"),
    "4 frames per call": dict(color=CAT[0], marker="s"),
    "8 frames per call": dict(color=CAT[1], marker="D"),
    "16 frames per call": dict(color=CAT[2], marker="^"),
    "4 past frames in, 1 out": dict(color=CAT[6], marker="v"),
    "4 past frames in, 8 out": dict(color=CAT[3], marker="P"),
}
# (title, folder, resolution, {label: (k, c)}, kind, dt, t, seeds, stable_only)
PANELS = [
    ("(a) KS, length 22", "ks22", 64,
     {"one-step": (1, 1), "4 frames per call": (1, 4), "8 frames per call": (1, 8), "16 frames per call": (1, 16)},
     "at", 0.25, 12.25, "[0-2]", True),
    ("(b) Heat", "heat_nu0.02", 64,
     {"one-step": (1, 1), "4 frames per call": (1, 4), "8 frames per call": (1, 8), "16 frames per call": (1, 16)},
     "at", 0.1, 19.7, "[0-2]", False),
    ("(c) KdV-Burgers, viscosity 0.1", "kdvb_nu0.1", 64,
     {"one-step": (1, 1), "4 frames per call": (1, 4), "8 frames per call": (1, 8), "16 frames per call": (1, 16)},
     "at", 0.1, 4.5, "[0-2]", False),
    ("(d) KdV-Burgers, viscosity 0.03", "kdvb_nu0.03", 64,
     {"one-step": (1, 1), "4 frames per call": (1, 4), "8 frames per call": (1, 8)},
     "at", 0.1, 4.5, "[0-4]", False),
    ("(e) Burgers, 32 points", "burgers", 32,
     {"one-step": (1, 1), "4 frames per call": (1, 4), "16 frames per call": (1, 16), "4 past frames in, 1 out": (4, 1)},
     "rollmean", None, None, "[0-2]", False),
    ("(f) KS, length 64, 16 points", "ks64", 16,
     {"one-step": (1, 1), "8 frames per call": (1, 8), "4 past frames in, 1 out": (4, 1),
      "4 past frames in, 8 out": (4, 8)},
     "at", 0.25, 2.5, "[0-2]", False),
]


def main():
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.2))
    used = []
    for ax, (title, folder, res, confs, kind, dt, t, seeds, stable) in zip(axes.flat, PANELS):
        steps_seen = set()
        for label, (k, c) in confs.items():
            xs, ms = [], []
            for steps, tag in TAGS.items():
                g = group(f"runs/{folder}/r{res}_k{k}_c{c}{tag}_s{seeds}", kind, dt, t, stable)
                if g is None:
                    continue
                xs.append(steps); ms.append(g["mean"])
                jitter = steps * np.exp(np.linspace(-0.06, 0.06, len(g["vals"])))
                ax.scatter(jitter, g["vals"], s=6, color=CONF[label]["color"], alpha=0.35, lw=0, zorder=2)
            if not xs:
                continue
            steps_seen.update(xs)
            ax.plot(xs, ms, lw=1.5, ms=4.5, color=CONF[label]["color"], marker=CONF[label]["marker"],
                    mec="white", mew=0.6, zorder=3, label=label)
            if label not in used:
                used.append(label)
        ax.set_xscale("log"); ax.set_yscale("log")
        ticks = sorted(steps_seen)
        ax.set_xticks(ticks); ax.set_xticklabels([f"{s // 1000}k" for s in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(ticks[0] / 1.5, ticks[-1] * 1.5)
        lo, hi = ax.get_ylim()
        if np.log10(hi / lo) < 1.5:  # less than ~1.5 decades: plain ticks at 1, 2, 3, 5 x 10^k
            cand = [m * 10.0 ** e for e in range(-7, 2) for m in (1, 2, 3, 5)]
            ax.set_yticks([v for v in cand if lo <= v <= hi])
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_ylim(lo, hi)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("training steps (batch 128)")
    for ax in axes[:, 0]:
        ax.set_ylabel("rollout error")
    handles = {h.get_label(): h for ax in axes.flat for h in ax.get_legend_handles_labels()[0]}
    fig.legend([handles[l] for l in used], used, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("experiments/training_budget/figures/budget_all.png", dpi=300)
    print("saved experiments/training_budget/figures/budget_all.png")


if __name__ == "__main__":
    main()
