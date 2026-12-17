"""Kolmogorov flow figure: (a) U-Net and (b) FFNO error along the rollout by chunk length (32k steps), (c) energy in
wavenumbers 21-32 along the rollout against the truth.

  python experiments/kolmogorov_2d/plot.py"""
import glob, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style
from kolmogorov_2d.spectrum import band

CS = (1, 2, 4, 8, 16)
COL = {1: CAT[0], 2: CAT[1], 4: CAT[2], 8: CAT[3], 16: CAT[4]}
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})


def gmean(curves):
    with np.errstate(all="ignore"):
        return np.exp(np.mean(np.log(np.clip(np.nan_to_num(np.array(curves, dtype=np.float64), nan=1e30, posinf=1e30), 1e-30, 1e30)), 0))


def runs(arch, tag, c):
    return [np.load(rd + "/eval.npz") for rd in sorted(glob.glob(f"runs/kf40/r64_{arch}2d_k1_c{c}_{tag}_s*"))]


def main():
    truth = band(torch.load("data/kf40.pt")["test"][:8, 4:].numpy())
    t = 0.25 * np.arange(1, 98)
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.3))
    for a, arch, title in ((ax[0], "unet", "(a) U-Net"), (ax[1], "ffno", "(b) FFNO, all 32 modes per axis")):
        for c in CS:
            zs = runs(arch, "b32k", c)
            a.plot(t, gmean([np.median(z["err"], 0) for z in zs]), color=COL[c], lw=1.4,
                   label=f"{c} frame{'s' if c > 1 else ''} per call")
        a.set_yscale("log"); a.set_ylim(1e-3, 30); a.set_xlabel("time"); a.set_ylabel("relative error (median, log)")
        a.set_title(title, loc="left")
    a = ax[2]
    a.plot(t, truth, color=INK, lw=2, label="true solution")
    for c in (1, 4, 8, 16):
        a.plot(t, gmean([band(z["pred"]) for z in runs("ffno", "b32k", c)]), color=COL[c], lw=1.4)
    a.plot(t, gmean([band(z["pred"]) for z in runs("unet", "b32k", 1)]), color=COL[1], lw=1.4, ls="--",
           label="U-Net, 1 frame per call")
    m16 = runs("ffno", "m16b32k", 1)
    if m16:
        a.plot(t, gmean([band(z["pred"]) for z in m16]), color=COL[1], lw=1.4, ls=":", label="FFNO, 16 modes, 1 frame per call")
    a.plot([], [], color=INK2, lw=1.4, label="FFNO, 32 modes (colors as in b)")
    a.set_yscale("log"); a.set_ylim(1e-9, 1e2); a.set_xlabel("time"); a.set_ylabel("energy in wavenumbers 21-32 (log)")
    a.set_title("(c) Energy where the data has almost none", loc="left")
    a.legend(frameon=False, loc="lower right")
    for a in ax:
        style(a)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("experiments/kolmogorov_2d/figures/kolmogorov.png", dpi=300)
    print("saved experiments/kolmogorov_2d/figures/kolmogorov.png")


if __name__ == "__main__":
    main()
