"""Figure for the trained linear separation example: rollout amplitudes for both training regimes and the learned
per-call gain against the optimal one. Reads results/trained_linear.json.

  python experiments/separation_example/plot_linear.py"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})
CS = (1, 2, 4, 8, 12, 16, 32)
COL = {1: CAT[0], 2: CAT[1], 4: CAT[2], 8: CAT[3], 16: CAT[4], 32: CAT[5], 12: CAT[6]}
T_RET = 0.462  # the observed mode is back to its starting value


def h_curve(ts, nu=1.0, b=1.5, k=1.0, nm=48):
    n = np.arange(1, nm + 1)
    L = np.diag(-nu * n ** 2.0) + b * (np.eye(nm, k=1) + np.eye(nm, k=-1))
    p = np.zeros(nm); p[0], p[1] = 1.0, k
    return np.array([(expm(t * L) @ p)[0] for t in ts])


def main():
    d = json.load(open("experiments/separation_example/results/trained_linear.json"))
    dt = d["dt"]
    tt = np.arange(1, len(d["truth_curve"]) + 1) * dt
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4))
    for a, reg, title in ((ax[0], "init", "(a) Trained on initial data only"),
                          (ax[2], "rec3", "(c) Trained on whole records (3 time units)")):
        a.plot(tt, d["truth_curve"], color=INK, lw=2, label="true solution")
        for c in CS:
            rs = d["runs"][f"{reg}_c{c}"]
            curve = np.exp(np.mean([np.log(np.maximum(r["amp_curve"], 1e-30)) for r in rs], 0))
            a.plot(tt, curve, color=COL[c], lw=1.3, ls="-" if c * dt > T_RET else "--",
                   label=f"{c} frame{'s' if c > 1 else ''} per call")
        a.set_yscale("log"); a.set_xlabel("time"); a.set_ylabel("rollout amplitude / initial amplitude")
        a.set_title(title, loc="left")
    ax[0].set_ylim(1e-3, 1e4)
    ax[2].set_ylim(1e-3, 1e4)
    ax[2].text(10, 0.3, "all seven chunk lengths overlap,\njust below the true solution", fontsize=7.5, color=INK2, ha="center")
    a = ax[1]
    durs = np.linspace(dt, 1.7, 120)
    a.plot(durs, h_curve(durs), color=INK, lw=1.6, label="best possible (theory)")
    for c in CS:
        g = [r["gain"][1] for r in d["runs"][f"init_c{c}"]]
        a.plot(c * dt, np.mean(g), "o", ms=7, color=COL[c], mec="white", mew=1.2, zorder=3)
        a.annotate(f"{c}", (c * dt, np.mean(g)), textcoords="offset points", xytext=(5, 4), fontsize=7, color=INK2)
    a.plot([], [], "o", ms=6, color=INK2, mec="white", label="trained networks (mean of 3 seeds)")
    a.axhline(1, color=INK2, lw=0.8)
    a.set_xscale("log"); a.set_xlabel("chunk duration (time)"); a.set_ylabel("growth factor per call")
    a.set_title("(b) Learned vs. best growth per call", loc="left")
    a.text(0.06, 0.985, "below 1: stable", fontsize=7, color=INK2, va="top")
    a.legend(frameon=False, loc="lower left")
    for a in ax:
        style(a)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, loc="lower center", ncol=8, bbox_to_anchor=(0.5, 0.0), title="panels (a), (c):",
               title_fontsize=7.5, alignment="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig("experiments/separation_example/figures/trained_linear.png", dpi=300)
    print("saved experiments/separation_example/figures/trained_linear.png")


if __name__ == "__main__":
    main()
