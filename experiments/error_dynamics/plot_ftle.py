"""Learned-map FTLE along the true trajectory, one point per seed, vs chunk length (KS L = 22, 4k steps).

  python experiments/error_dynamics/plot_ftle.py"""
import glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style, diverged

LAM = 0.063
groups = [("c=1", "runs/ks22/r64_k1_c1_s[0-9]"), ("c=2", "runs/ks22/r64_k1_c2_s[0-9]"), ("c=4", "runs/ks22/r64_k1_c4_s[0-9]"),
          ("c=8", "runs/ks22/r64_k1_c8_s[0-9]"), ("c=16", "runs/ks22/r64_k1_c16_s[0-9]")]
extra = [(sys.argv[i + 1], sys.argv[i]) for i in range(1, len(sys.argv) - 1, 2)]
groups += extra
fig, ax = plt.subplots(figsize=(7.5 if not extra else 9.5, 3.8))
rng = np.random.default_rng(0)
for i, (lab, pat) in enumerate(groups):
    ft, un = [], []
    for d in sorted(glob.glob(pat)):
        try:
            ft.append(json.load(open(f"{d}/dynamics.json"))["ftle_truth"])
        except FileNotFoundError:
            continue
        e = np.load(f"{d}/eval.npz")["err"]
        un.append(diverged(e))
    ft, un = np.array(ft), np.array(un)
    x = i + rng.uniform(-0.12, 0.12, len(ft))
    ax.scatter(x[~un], ft[~un], s=36, color=CAT[0], edgecolor="white", linewidth=1.5, zorder=3, label="stable rollout" if i == 0 else None)
    ax.scatter(x[un], ft[un], s=46, marker="X", color=CAT[7], edgecolor="white", linewidth=1, zorder=4, label="diverging rollout" if i == 0 else None)
    ax.text(i, 1.05, f"{un.sum()}/{len(un)}", ha="center", fontsize=8, color=INK2)
ax.axhline(LAM, color=INK2, ls="--", lw=1)
ax.text(len(groups) - 0.5, LAM * 1.12, "true λ = 0.063", ha="right", fontsize=7, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.04, 1.3)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
ax.set_ylabel("learned-map FTLE along the true trajectory")
ax.set_title("Spurious unstable directions by chunk size (KS L = 22, 10 seeds; numbers = unstable seeds)", fontsize=10, color=INK)
ax.legend(fontsize=7, frameon=False, loc="center right"); style(ax)
fig.tight_layout(); fig.savefig("experiments/error_dynamics/figures/ftle_seeds.png", dpi=300)
print("saved experiments/error_dynamics/figures/ftle_seeds.png")
