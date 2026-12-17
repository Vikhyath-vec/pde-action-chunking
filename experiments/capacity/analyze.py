"""Does network width or training-set size move the best chunk length? KS (L = 22), chunk lengths 1 to 32,
widths 32 / 64 / 128 and 128 / 512 training trajectories.

  python experiments/capacity/analyze.py"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, style, diverged

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})
CS = (1, 2, 4, 8, 16, 32)
IDX = round(12.25 / 0.25) - 1
VARIANTS = [("width 32", "_w32", CAT[0]), ("width 64 (baseline)", "", CAT[2]), ("width 128", "_w128", CAT[6]),
            ("width 64, 128 trajectories", "_n128", CAT[1])]


def collect(tag, c):
    errs, eps, dv, n = [], [], 0, 0
    for d in sorted(glob.glob(f"runs/ks22/r64_k1_c{c}{tag}_s[0-2]")):
        if not os.path.exists(f"{d}/eval.npz"):
            continue
        z = np.load(f"{d}/eval.npz"); e = z["err"]; n += 1
        eps.append(float(z["eps"][-1]))
        if diverged(e):
            dv += 1
        else:
            errs.append(float(np.median(e[:, IDX])))
    return errs, eps, dv, n


def main():
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for label, tag, col in VARIANTS:
        rows = {c: collect(tag, c) for c in CS}
        cs = [c for c in CS if rows[c][3]]
        if not cs:
            continue
        err = {c: (np.mean(rows[c][0]) if rows[c][0] else np.nan, np.std(rows[c][0]) if rows[c][0] else np.nan) for c in cs}
        eps = {c: np.mean(rows[c][1]) for c in cs}
        ok = [c for c in cs if not np.isnan(err[c][0])]
        best = min(ok, key=lambda c: err[c][0]) if ok else None
        pred = min(cs, key=lambda c: eps[c] / c)
        out[label] = dict(err=err, eps=eps, div={c: rows[c][2:] for c in cs}, best_c=best, argmin_eps_over_c=pred)
        print(f"{label:28s} best c = {best}, argmin eps_c/c = {pred}; error by c: " +
              " ".join(f"{c}:{err[c][0]:.4f}" for c in cs) + "  diverged: " + " ".join(f"{c}:{rows[c][2]}/{rows[c][3]}" for c in cs))
        axes[0].errorbar(ok, [err[c][0] for c in ok], yerr=[err[c][1] for c in ok], fmt="o-", ms=3.5, lw=1.6, capsize=2,
                         color=col, label=label)
        axes[1].plot(cs, [eps[c] / c for c in cs], "o-", ms=3.5, lw=1.6, color=col, label=label)
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(CS); ax.set_xticklabels([str(c) for c in CS])
        ax.set_xlabel("frames predicted per model call"); style(ax)
    axes[0].set_ylabel("rollout error at t = 12.25"); axes[0].set_title("(a) Rollout error", loc="left")
    axes[1].set_ylabel("teacher-forced error per predicted frame"); axes[1].set_title("(b) The $\\varepsilon_c / c$ rule", loc="left")
    for ax, ticks in ((axes[0], [0.008, 0.01, 0.02, 0.03, 0.04]), (axes[1], [3e-4, 4e-4, 6e-4, 1e-3, 1.5e-3])):
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig("experiments/capacity/figures/capacity.png", dpi=300)
    json.dump(out, open("experiments/capacity/results/ks22_capacity.json", "w"), indent=1, default=str)
    print("saved experiments/capacity/figures/capacity.png")


if __name__ == "__main__":
    main()
