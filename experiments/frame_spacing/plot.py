"""Error at a fixed physical time and instability rate vs frame spacing, KS (L = 22).

  python experiments/frame_spacing/plot.py"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, SEQ, INK, INK2, style, diverged


def main():
    cfgs = {1: (0.05, [1, 10, 20, 40]), 2: (0.1, [1, 5, 10, 20]), 5: (0.25, [1, 2, 4, 8]), 10: (0.5, [1, 2, 4])}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    series = {"c=1 (one-step)": {}, "τ=0.5": {}, "τ=1": {}, "τ=2": {}}
    unst = {}
    for st, (dt, cs) in cfgs.items():
        base = "runs/ks22_fine" + ("" if st == 1 else f"_st{st}")
        for c in cs:
            key = "c=1 (one-step)" if c == 1 else f"τ={c * dt:g}"
            if key not in series:
                continue
            vals, nu = [], 0
            for d in sorted(glob.glob(f"{base}/r64_k1_c{c}_s[0-9]")):
                e = np.load(f"{d}/eval.npz")["err"]
                if diverged(e):
                    nu += 1
                    continue
                vals.append(np.median(e, 0)[round(12 / dt) - 1])
            series[key][dt] = (np.mean(vals), np.std(vals), len(vals)) if vals else (np.nan, np.nan, 0)
            unst.setdefault(key, {})[dt] = (nu, nu + len(vals))
    ax = axes[0]
    for i, (key, pts) in enumerate(series.items()):
        dts = sorted(pts)
        ax.errorbar(dts, [pts[d][0] for d in dts], yerr=[pts[d][1] for d in dts], fmt="o-", lw=2, ms=6, capsize=3,
                    color=INK2 if i == 0 else SEQ[2 * i], label=key)
    last = {}
    for dt, pat, c in ((0.05, "runs/ks22_fine/r64_k1_c40_last_s[0-9]", 40), (0.1, "runs/ks22_fine_st2/r64_k1_c20_last_s[0-9]", 20),
                       (0.25, "runs/ks22/r64_k1_c8_last_s[0-2]", 8)):
        v = []
        for dd in sorted(glob.glob(pat)):
            e = np.load(f"{dd}/eval.npz")["err"]
            idx = np.arange(c - 1, e.shape[1], c)
            m = np.median(e[:, idx], 0)
            v.append(m[np.argmin(abs((idx + 1) * dt - 12))])
        if v:
            last[dt] = (np.mean(v), np.std(v))
    if last:
        dl = sorted(last)
        ax.errorbar(dl, [last[x][0] for x in dl], yerr=[last[x][1] for x in dl], fmt="s--", lw=2, ms=6, capsize=3,
                    color=CAT[1], label="τ=2, last-frame loss")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("frame interval Δt (steps to T=24: 48 … 480)")
    ax.set_ylabel("median nRMSE at T=12 (stable seeds)"); ax.set_title("Error at fixed physical time", fontsize=10, color=INK)
    ax.set_ylim(8e-3, 7e-2); ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center"); style(ax)
    ax = axes[1]
    keys = list(series)
    dts = [0.05, 0.1, 0.25, 0.5]
    w = 0.18
    for i, key in enumerate(keys):
        frac = [unst[key][d][0] / unst[key][d][1] if d in unst.get(key, {}) else np.nan for d in dts]
        ax.bar(np.arange(4) + (i - 1.5) * w, frac, width=w - 0.02, color=INK2 if i == 0 else SEQ[2 * i], label=key)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"Δt={d:g}" for d in dts])
    ax.set_ylabel("fraction of seeds unstable (of 3)"); ax.set_ylim(0, 1)
    ax.set_title("Catastrophic instability vs frame rate", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig("experiments/frame_spacing/figures/time_step.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
