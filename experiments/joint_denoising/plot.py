"""Per-position error inside one call for the joint-denoising and refinement decoders vs the linear head.
Solid lines: decoders that can tell chunk positions apart. Dashed: positions are interchangeable.
Mean over three seeds, band is min to max.

  python experiments/joint_denoising/plot.py"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from main_figures import SER, GREY, INK, GRID

matplotlib.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                            "ytick.labelsize": 7.5, "legend.fontsize": 6.5})

OUT = "experiments/joint_denoising/figures"
ARMS = [("Direct regression, K = 4", "ref4attn", SER[0], "-"),
        ("Denoise, D = 1", "dif1attnbi", SER[1], "--"),
        ("Denoise, D = 1, chunk positions", "dif1attnbicpos", SER[1], "-"),
        ("Denoise, D = 4", "dif4attnbi", SER[2], "--"),
        ("Denoise, D = 4, chunk positions", "dif4attnbicpos", SER[2], "-"),
        ("Denoise, D = 4, causal", "dif4attncau", SER[3], "--")]

os.makedirs(OUT, exist_ok=True)
fig, ax = plt.subplots(figsize=(4.0, 2.8))
for lab, pat, col, ls in ARMS:
    rds = sorted(glob.glob(f"runs/ks_memno_nu0.1_s384/r128_memnone_{pat}_c8_w64_s*"))
    assert rds, f"no runs for {pat}"
    E = np.array([json.load(open(f"{rd}/metrics.json"))["eps"] for rd in rds])
    x = np.arange(1, E.shape[1] + 1)
    ax.fill_between(x, E.min(0), E.max(0), color=col, alpha=0.18, linewidth=0)
    ax.plot(x, E.mean(0), color=col, linewidth=2.0, linestyle=ls, label=lab)
ax.set_yscale("log")
ax.set_xlabel("Position within the call")
ax.set_ylabel("Relative error of one call")
ax.set_xticks(np.arange(1, 9))
ax.grid(True, which="major", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GREY)
ax.tick_params(colors=GREY, labelcolor=INK)
ax.legend(frameon=False, fontsize=6.0, loc="center left", labelcolor=INK)
fig.tight_layout()
fig.savefig(f"{OUT}/per_position_error.png", dpi=300)
print(f"wrote {OUT}/per_position_error.png")
