"""Figures for the small memory studies on KS (viscosity 0.1): history input vs chunking at grids 32 and 64.

  python experiments/memory_small/plot.py"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style


def plot_memory_protocol():
    ref = {32: {"FFNO": 0.446, "Multi Input": 0.308, "S4FFNO": 0.108}, 64: {"FFNO": 0.033, "Multi Input": 0.046, "S4FFNO": 0.011}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, res in zip(axes, (32, 64)):
        labels, mus, sds, cols = [], [], [], []
        for k, c, lab, col in ((1, 1, "k=1, c=1\n(FFNO)", CAT[0]), (1, 4, "k=1, c=4", CAT[0]), (4, 1, "k=4, c=1\n(Multi Input)", CAT[2]), (4, 4, "k=4, c=4", CAT[2])):
            v = [np.load(f"{d}/eval.npz")["err"][:, :22].mean() for d in sorted(glob.glob(f"runs/ks_nu0.1/r{res}_k{k}_c{c}_memno_s[0-9]"))]
            labels.append(lab); mus.append(np.mean(v)); sds.append(np.std(v)); cols.append(col)
        x = np.arange(4)
        ax.bar(x, mus, yerr=sds, capsize=3, color=cols, alpha=[0.55, 1, 0.55, 1] if False else 0.9, width=0.6)
        for i, (mu, a) in enumerate(zip(mus, [0.5, 1, 0.5, 1])):
            ax.bar(x[i], mu, color=cols[i], alpha=a, width=0.6)
        for j, (name, v) in enumerate(ref[res].items()):
            ax.axhline(v, color=[INK2, CAT[2], CAT[1]][j], lw=1.2, ls=[":", "--", "-."][j], label=f"MemNO {name} ({v})")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_yscale("log")
        ax.set_ylabel("mean nRMSE over frames 4–25"); ax.set_title(f"res {res} (ours: 512 traj, h=64, 4k steps; 3 seeds)", fontsize=10, color=INK)
        ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig("experiments/memory_small/figures/memory_protocol.png", dpi=300); plt.close(fig)


def plot_history(data="ks_nu0.1", tag="n512", dt=0.1, out="experiments/memory_small/figures/ks_history.png", title="KS ν=0.1"):
    """Survival time (median over test trajectories of the first time nRMSE > 0.5) and early error vs c."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, res in zip(axes, (32, 64)):
        for j, k in enumerate((1, 4)):
            mu, sd, cs = [], [], []
            for c in (1, 4, 16):
                v = []
                for d in sorted(glob.glob(f"runs/{data}/r{res}_k{k}_c{c}{'_' + tag if tag else ''}_s[0-9]")):
                    e = np.load(f"{d}/eval.npz")["err"]
                    t = (np.arange(e.shape[1]) + 1) * dt
                    v.append(np.median([t[np.argmax(r > 0.5)] if (r > 0.5).any() else t[-1] for r in e]))
                if v:
                    cs.append(c); mu.append(np.mean(v)); sd.append(np.std(v))
            ax.errorbar(cs, mu, yerr=sd, fmt="o-", lw=2, ms=6, capsize=3, color=[CAT[0], CAT[2]][j],
                        label=f"k={k} ({'no history' if k == 1 else '4-frame history'})")
        ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1", "4", "16"])
        ax.set_xlabel("chunk c"); ax.set_ylabel("survival time (nRMSE < 0.5)")
        ax.set_title(f"{title}, res {res} (3 seeds)", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


if __name__ == "__main__":
    plot_memory_protocol()
    plot_history()
