"""Burgers figures: memory vs chunking at grids 32 and 64, and error vs observed resolution.

  python experiments/partial_observation/plot_burgers.py"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, SEQ, INK, INK2, style


def plot_memory(dt=0.02, out="experiments/partial_observation/figures/burgers_memory.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, res in zip(axes[:2], (32, 64)):
        for j, k in enumerate((1, 4)):
            mu, sd = [], []
            for c in (1, 4, 16):
                v = [np.median(np.load(f"{d}/eval.npz")["err"].mean(1)) for d in sorted(glob.glob(f"runs/burgers/r{res}_k{k}_c{c}_s[0-9]"))]
                mu.append(np.mean(v)); sd.append(np.std(v))
            ax.errorbar([1, 4, 16], mu, yerr=sd, fmt="o-", lw=2, ms=6, capsize=3, color=[CAT[0], CAT[2]][j],
                        label=f"k={k} ({'no history' if k == 1 else '4-frame history'})")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1", "4", "16"])
        ax.set_xlabel("chunk c"); ax.set_ylabel("mean nRMSE over the rollout (median traj)")
        ax.set_title(f"Burgers ν=0.01/π, res {res} (3 seeds)", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    ax = axes[2]
    for i, c in enumerate((1, 4, 16)):
        cur = {k: np.mean([np.median(np.load(f"{d}/eval.npz")["err"], 0) for d in sorted(glob.glob(f"runs/burgers/r32_k{k}_c{c}_s[0-9]"))], 0) for k in (1, 4)}
        t = (np.arange(len(cur[1])) + 1) * dt
        ax.plot(t, cur[1] - cur[4], color=SEQ[2 * i + 1], lw=2, label=f"c={c}")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("rollout time"); ax.set_ylabel("memory gain: nRMSE(k=1) − nRMSE(k=4)")
    ax.set_title("Res 32: memory gain over time (cf. MemNO Fig. 6b)", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


def plot_resolution(out="experiments/partial_observation/figures/burgers_resolution.png"):
    # unobserved energy fraction of the test fields at each resolution
    omega = {16: 4.34e-2, 32: 1.03e-2, 64: 1.28e-3, 128: 4.48e-5}
    R = sorted(omega)

    def per_seed(res, k, c):
        return np.array([np.median(np.load(f"{d}/eval.npz")["err"].mean(1)) for d in sorted(glob.glob(f"runs/burgers/r{res}_k{k}_c{c}_s[0-9]"))])
    v = {(r, k, c): per_seed(r, k, c) for r in R for k in (1, 4) for c in (1, 16)}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ax = axes[0]
    for j, (k, c) in enumerate(((1, 1), (4, 1), (1, 16), (4, 16))):
        ax.errorbar(R, [v[r, k, c].mean() for r in R], yerr=[v[r, k, c].std() for r in R], fmt="o-" if k == 1 else "s--", lw=2, ms=6,
                    capsize=3, color=[CAT[0], CAT[0], CAT[2], CAT[2]][j], label=f"k={k}, c={c}")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(R); ax.set_xticklabels([str(r) for r in R])
    ax.set_xlabel("observed resolution (points)"); ax.set_ylabel("mean nRMSE over the rollout (median traj)")
    ax.set_title("Burgers ν=0.01/π: error vs resolution (3 seeds)", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    ax = axes[1]
    x = [omega[r] for r in R]
    for lab, num, den, col, fmt in (("chunk gain, k=1: c=1 / c=16", (1, 1), (1, 16), CAT[2], "o-"),
                                    ("memory gain, c=1: k=1 / k=4", (1, 1), (4, 1), CAT[0], "o-"),
                                    ("memory gain, c=16: k=1 / k=4", (1, 16), (4, 16), CAT[0], "s--")):
        # ratio of seed means; error bar = first-order propagation of the seed std
        m = np.array([v[(r,) + num].mean() / v[(r,) + den].mean() for r in R])
        s = m * np.array([np.hypot(v[(r,) + num].std() / v[(r,) + num].mean(), v[(r,) + den].std() / v[(r,) + den].mean()) for r in R])
        ax.errorbar(x, m, yerr=s, fmt=fmt, lw=2, ms=6, capsize=3, color=col, label=lab)
    for r, xx in zip(R, x):
        ax.annotate(f"res {r}", (xx, 0.68), ha="center", fontsize=7, color=INK2)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log", base=2); ax.set_ylim(0.62, 6)
    ax.set_yticks([0.75, 1, 1.5, 2, 3, 4]); ax.set_yticklabels(["0.75", "1", "1.5", "2", "3", "4"])
    ax.set_xlim(1.5e-5, 0.15)
    ax.set_xlabel("unobserved energy fraction ω_f"); ax.set_ylabel("error ratio (>1 = helps)")
    ax.set_title("Gains grow with the unobserved fraction", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


if __name__ == "__main__":
    plot_memory()
    plot_resolution()
