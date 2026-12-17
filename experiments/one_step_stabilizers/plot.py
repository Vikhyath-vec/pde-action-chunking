"""One-step stabilizers (residual form, input noise, spectral norm) vs chunking on KS (L = 22), 10 seeds each.
Left: learned-map FTLE along the true trajectory. Right: error at t = 12.25 of the stable seeds.

  python experiments/one_step_stabilizers/plot.py [compact]"""
import glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style, diverged

LAM, DT, T_READ = 0.063, 0.25, 12.25
groups = [("c=1", "r64_k1_c1"), ("c=1\nresidual", "r64_k1_c1_res"), ("c=1\nnoise 0.01", "r64_k1_c1_noise01"),
          ("c=1\nnoise 0.03", "r64_k1_c1_noise03"), ("c=1\nsolver noise 0.01", "r64_k1_c1_snoise01"),
          ("c=1\nspec. norm", "r64_k1_c1_sn"), ("c=8", "r64_k1_c8"), ("c=8\nnoise 0.01", "r64_k1_c8_noise01"),
          ("c=8\nsolver noise 0.01", "r64_k1_c8_snoise01"), ("c=8\nspec. norm", "r64_k1_c8_sn")]
COMPACT = len(sys.argv) > 1 and sys.argv[1] == "compact"
fig, axes = plt.subplots(1, 2, figsize=(10, 2.9) if COMPACT else (13, 4.0))
rng = np.random.default_rng(0)
for i, (lab, g) in enumerate(groups):
    ft, un, e12 = [], [], []
    for d in sorted(glob.glob(f"runs/ks22/{g}_s[0-9]")):
        e = np.load(f"{d}/eval.npz")["err"]
        ft.append(json.load(open(f"{d}/dynamics.json"))["ftle_truth"])
        un.append(diverged(e))
        e12.append(np.median(e[:, round(T_READ / DT) - 1]))
    ft, un, e12 = np.array(ft), np.array(un), np.array(e12)
    x = i + rng.uniform(-0.12, 0.12, len(ft))
    ax = axes[0]
    ax.scatter(x[~un], ft[~un], s=36, color=CAT[0], edgecolor="white", linewidth=1.5, zorder=3, label="stable rollout" if i == 0 else None)
    ax.scatter(x[un], ft[un], s=46, marker="X", color=CAT[7], edgecolor="white", linewidth=1, zorder=4, label="diverging rollout" if i == 0 else None)
    ax.text(i, 2.6, f"{un.sum()}/{len(un)}", ha="center", fontsize=8, color=INK2)
    ax = axes[1]
    if (~un).any():
        ax.scatter(x[~un], e12[~un], s=36, color=CAT[0] if g.startswith("r64_k1_c1") else CAT[2], edgecolor="white", linewidth=1.5, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [e12[~un].mean()] * 2, color=INK, lw=1.5, zorder=4)
    ax.text(i, 0.09, f"{(~un).sum()}" if COMPACT else f"{(~un).sum()} stable", ha="center", fontsize=7.5, color=INK2)
ax = axes[0]
ax.axhline(LAM, color=INK2, ls="--", lw=1)
ax.text(len(groups) - 0.5, LAM * 1.12, "true λ = 0.063", ha="right", fontsize=7, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.04, 3.2)
ax.set_ylabel("learned FTLE along truth" if COMPACT else "learned-map FTLE along the true trajectory")
ax.set_title("Spurious unstable directions (numbers = diverging seeds)", fontsize=10, color=INK)
ax.legend(fontsize=7, frameon=False, loc="center right")
ax = axes[1]
ax.set_yscale("log"); ax.set_ylim(0.007, 0.11)
ax.set_ylabel(f"nRMSE at t={T_READ}" if COMPACT else f"nRMSE at t={T_READ}, stable seeds (bar = mean)")
ax.set_title("Accuracy of the stable seeds" + (" (numbers = stable seeds)" if COMPACT else ""), fontsize=10, color=INK)
for ax in axes:
    short = ["c=1", "c=1\nresid.", "c=1\nnoise\n1%", "c=1\nnoise\n3%", "c=1\nsolver\n1%", "c=1\nSN", "c=8",
             "c=8\nnoise\n1%", "c=8\nsolver\n1%", "c=8\nSN"]
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(short if COMPACT else [g[0] for g in groups], fontsize=7.5); style(ax)
if not COMPACT:
    fig.suptitle("KS (L = 22), 4k steps: one-step stabilizers vs chunking (10 seeds each; c=8 solver noise 5, c=8 spec. norm 3)", fontsize=10.5, color=INK)
out = "experiments/one_step_stabilizers/figures/remedies_compact.png" if COMPACT else "experiments/one_step_stabilizers/figures/remedies.png"
fig.tight_layout(); fig.savefig(out, dpi=300)
print("saved", out)
