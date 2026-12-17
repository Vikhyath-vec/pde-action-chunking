"""Control figures for the KS (L = 22) chunk-length study (training budget, last-frame loss, frame rate)
and the absolute error on heat.

  python experiments/chunk_length/plot_controls.py"""
import glob, os
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, SEQ, INK, style, diverged

OUT = "experiments/chunk_length/figures"


def med(d, dt, at, boundary_c=None):
    e = np.load(f"{d}/eval.npz")["err"]
    idx = np.arange(e.shape[1]) if boundary_c is None else np.arange(boundary_c - 1, e.shape[1], boundary_c)
    if diverged(e[:, idx]):  # instability judged on the frames that are fed back
        return np.nan
    m = np.median(e[:, idx], 0)
    t = (idx + 1) * dt
    return m[np.argmin(abs(t - at))]


def seeds(pattern, dt, at, boundary_c=None):
    v = np.array([med(d, dt, at, boundary_c) for d in sorted(glob.glob(pattern)) if os.path.exists(f"{d}/eval.npz")])
    v = v[np.isfinite(v)]
    return (v.mean(), v.std(), len(v)) if len(v) else (np.nan, np.nan, 0)


def controls():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    # (a) training budget
    ax = axes[0]
    cs = [1, 4, 8, 16]
    for j, (tag, lab) in enumerate([("", "4k steps"), ("_long", "16k steps")]):
        st = [seeds(f"runs/ks22/r64_k1_c{c}{tag}_s[0-9]", .25, 12.25) for c in cs]
        ax.errorbar(cs, [s[0] for s in st], yerr=[s[1] for s in st], fmt="o-", color=CAT[j], lw=2, ms=6, capsize=3,
                    label=lab + " (n=" + "/".join(str(s[2]) for s in st) + ")")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("chunk c"); ax.set_ylabel("median nRMSE at t=12.25")
    ax.set_title("Training budget", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    # (b) loss on all frames vs last frame only, measured at chunk boundaries
    ax = axes[1]
    cs = [4, 8, 16]
    for j, (tag, lab) in enumerate([("", "loss on all c frames"), ("_last", "loss on last frame only")]):
        st = [seeds(f"runs/ks22/r64_k1_c{c}{tag}_s[0-9]", .25, 12.25, boundary_c=c) for c in cs]
        ax.errorbar(cs, [s[0] for s in st], yerr=[s[1] for s in st], fmt="o-", color=CAT[j + 2], lw=2, ms=6, capsize=3,
                    label=lab + " (n=" + "/".join(str(s[2]) for s in st) + ")")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("chunk c"); ax.set_ylabel("median nRMSE at chunk boundary ≈ t=12")
    ax.set_title("What to supervise", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    # (c) frame rate: error vs physical chunk duration tau
    ax = axes[2]
    for j, (st, dt) in enumerate([(1, .25), (2, .5), (4, 1.0)]):
        base = "runs/ks22" + ("" if st == 1 else f"_st{st}")
        cs = sorted({int(os.path.basename(d).split("_c")[1].split("_")[0]) for d in glob.glob(f"{base}/r64_k1_c*_s0")
                     if "long" not in d and "last" not in d})
        pts = [(c * dt, seeds(f"{base}/r64_k1_c{c}_s[0-9]", dt, 12.25)) for c in cs]
        ax.plot([p[0] for p in pts], [p[1][0] for p in pts], "o-", color=SEQ[2 + 2 * j], lw=2, ms=6, label=f"Δt = {dt:g}")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("chunk duration τ = cΔt (time units)")
    ax.set_ylabel("median nRMSE at t=12.25"); ax.set_title("Frame rate (seed 0 for Δt ≥ 0.5)", fontsize=10, color=INK)
    ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(f"{OUT}/ks22_controls.png", dpi=300); plt.close(fig)


def heat_abs():
    u = torch.load("data/heat_nu0.02.pt")["test"].numpy()
    norms = np.linalg.norm(u, axis=-1)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, c in enumerate([1, 2, 4, 8, 16, 32]):
        curves = []
        for d in sorted(glob.glob(f"runs/heat_nu0.02/r64_k1_c{c}_s[0-9]")):
            e = np.load(f"{d}/eval.npz")["err"]
            curves.append(np.median(e * norms[:, 4:] / norms[:, [3]], 0))
        m = np.mean(curves, 0)
        t = (np.arange(len(m)) + 1) * 0.1
        ax.plot(t, m, color=SEQ[i], lw=2, label=f"c={c} (n={len(curves)})")
    ax.set_yscale("log"); ax.set_xlabel("rollout time (slowest-mode decay time 1/ν = 50)")
    ax.set_ylabel("absolute error / ‖u₀‖ (median)"); ax.set_title("Heat: absolute error flattens", fontsize=10, color=INK)
    ax.legend(fontsize=7, frameon=False, ncol=2); style(ax)
    fig.tight_layout(); fig.savefig(f"{OUT}/heat_absolute.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    controls()
    heat_abs()
    print("saved ks22_controls.png, heat_absolute.png")
