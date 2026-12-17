"""KdV-Burgers viscosity sweep figure: (a) error relative to one-step vs chunk length, (b) per-call error growth with
chunk length and damping by the true PDE, (c) 8-frame vs one-step error over the rollout.

  python experiments/dissipation/plot.py"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, SEQ, INK2, style, diverged

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})
NUS = ("0", "0.001", "0.003", "0.01", "0.03", "0.1")
COLS = {"0": SEQ[6], "0.001": SEQ[4], "0.003": SEQ[3], "0.01": SEQ[2], "0.03": SEQ[1], "0.1": SEQ[0]}
LS = {"0.1": ":"}
CS = (1, 2, 4, 8, 16)
DT, T_A = 0.1, 4.5
IDX = round(T_A / DT) - 1


def seeds(nu, c, max_seed=None):
    ds = [d for d in sorted(glob.glob(f"runs/kdvb_nu{nu}/r64_k1_c{c}_s[0-9]")) if os.path.exists(f"{d}/eval.npz")]
    return ds if max_seed is None else [d for d in ds if int(d.rsplit("_s", 1)[1]) < max_seed]


def curves(nu, c):
    """Per-seed median-over-trajectories error curves of the non-diverged models, (n_seeds, n_frames)."""
    out = []
    for d in seeds(nu, c):
        e = np.load(f"{d}/eval.npz")["err"]
        if not diverged(e):
            out.append(np.median(e, axis=0))
    return np.array(out)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0))
    eg = json.load(open("experiments/error_dynamics/results/error_growth.json")) if os.path.exists("experiments/error_dynamics/results/error_growth.json") else {}
    gam, damp, xs = [], [], []
    for j, nu in enumerate(NUS):
        cv = {c: curves(nu, c) for c in CS}
        if not len(cv[1]):
            continue
        ref = np.mean(cv[1][:, IDX])
        cs = [c for c in CS if len(cv[c])]
        axes[0].errorbar(cs, [np.mean(cv[c][:, IDX]) / ref for c in cs], yerr=[np.std(cv[c][:, IDX]) / ref for c in cs],
                         fmt="o" + LS.get(nu, "-"), ms=3.5, lw=1.6, capsize=2, color=COLS[nu], label=f"ν = {nu}")
        eps = {c: np.mean([float(np.load(f"{d}/eval.npz")["eps"][-1]) for d in seeds(nu, c)]) for c in cs}
        xs.append(j)
        gam.append(np.polyfit(np.log(list(eps)), np.log(list(eps.values())), 1)[0])
        print(f"nu={nu:6s} " + " ".join(f"c{c}: {np.mean(cv[c][:, IDX]) / ref:.2f}+-{np.std(cv[c][:, IDX]) / ref:.2f} (n={len(cv[c])})"
                                        for c in cs[1:]) + f"  gamma {gam[-1]:.2f}")
        k = f"runs/kdvb_nu{nu}/r64_k1_c1_s0"
        damp.append(eg[k]["growth_residual"]["8"] if k in eg else np.nan)
        if len(cv[8]):
            # running mean over one 8-frame chunk
            sm = lambda y: np.convolve(y, np.ones(8) / 8, mode="valid")
            r = sm(np.median(cv[8], 0)) / sm(np.median(cv[1], 0))
            t = (np.arange(len(r)) + 8) * DT
            axes[2].plot(t, r, LS.get(nu, "-"), lw=1.6, color=COLS[nu], label=f"ν = {nu}")
    ax = axes[0]
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log", base=2); ax.set_xticks(CS); ax.set_xticklabels([str(c) for c in CS])
    ax.set_xlabel("frames predicted per model call"); ax.set_ylabel(f"rollout error / one-step error (t = {T_A})")
    ax.set_title("(a) Chunking vs dissipation", loc="left")
    ax.legend(frameon=False, title="viscosity", title_fontsize=7, ncol=2)
    ax = axes[1]
    labels = [NUS[j] for j in xs]
    ax.plot(xs, gam, "o-", color=CAT[0], lw=1.6, ms=4, label="per-call error growth exponent $\\gamma$\n($\\varepsilon_c \\propto c^{\\gamma}$; $\\gamma = 1$: no gain)")
    ax.plot(xs, damp, "s--", color=CAT[1], lw=1.6, ms=4, label="growth of the one-step model's\nerror under the PDE, 8 frames")
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_xlabel("viscosity ν")
    ax.set_ylim(0.3, 1.1); ax.set_title("(b) Why: errors stop accumulating", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=6.6)
    ax = axes[2]
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_yscale("log"); ax.set_yticks([0.5, 0.7, 1, 1.5, 2]); ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0.4, 2.6)
    ax.set_xlabel("rollout time"); ax.set_ylabel("8-frame error / one-step error")
    ax.set_title("(c) Over the rollout (all seeds)", loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.6)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig("experiments/dissipation/figures/kdvb.png", dpi=300)
    print("saved experiments/dissipation/figures/kdvb.png")


if __name__ == "__main__":
    main()
