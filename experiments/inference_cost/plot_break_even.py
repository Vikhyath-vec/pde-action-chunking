"""Break-even figure: query cost vs the cheapest equally accurate solver, and queries needed to break even.

  python experiments/inference_cost/plot_break_even.py"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style


def main(T="16"):
    d = json.load(open("experiments/inference_cost/results/break_even_ks22.json"))
    cl = d["classical"]

    def matched(fam, err, key):
        ff = [r for r in cl if r["method"] == fam and r[f"err_mean@{T}"] <= err]
        return min(r[f"{key}@{T}"] for r in ff) if ff else np.nan
    rs = [r for r in d["surrogates"] if not r["last_only"] and r["steps"] == 4000 and r[f"err_mean@{T}"] < 1]
    cs = sorted({r["c"] for r in rs})
    med = lambda c, f: np.median([f(r) for r in rs if r["c"] == c])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for lab, f, col, ls in [("surrogate, CPU 1 thread", lambda r: r[f"cN_cpu1@{T}"], CAT[0], "-"),
                            ("surrogate, MPS", lambda r: r[f"cN_mps@{T}"], CAT[0], "--"),
                            ("matched IMEX Euler (naive)", lambda r: matched("IMEX-Euler", r[f"err_mean@{T}"], "cost"), CAT[1], "-"),
                            ("matched ETDRK4 (spectral)", lambda r: matched("ETDRK4", r[f"err_mean@{T}"], "cost"), CAT[2], "-")]:
        ax.plot(cs, [med(c, f) * 1e3 for c in cs], marker="o", ls=ls, color=col, lw=2, ms=6, label=lab)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("chunk c"); ax.set_ylabel(f"seconds per query × 10³ (T={T})")
    ax.set_title("Query cost vs the cheapest equally accurate solver", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    ax = axes[1]
    allr = [r for r in d["surrogates"] if r[f"err_mean@{T}"] < 1]
    series = [("4k steps, loss on all frames", 4000, False, "-", CAT[0]), ("4k steps, last-frame loss", 4000, True, "-", CAT[2]),
              ("16k steps, loss on all frames", 16000, False, "--", CAT[1])]
    for lab, steps, last, ls, col in series:
        sub = [r for r in allr if r["steps"] == steps and bool(r["last_only"]) == last]
        cs_ = sorted({r["c"] for r in sub})
        q = []
        for c in cs_:
            vals = []
            for r in sub:
                if r["c"] != c:
                    continue
                cc = matched("IMEX-Euler", r[f"err_mean@{T}"], "cost")
                vals.append(r["S_mps"] / (cc - r[f"cN_mps@{T}"]) if cc > r[f"cN_mps@{T}"] else np.inf)
            q.append(np.median(vals))
        q = np.array(q); cs_ = np.array(cs_); fin = np.isfinite(q)
        ax.plot(cs_[fin], q[fin], "o", ls=ls, color=col, lw=2, ms=7, label=lab)
        ax.plot(cs_[~fin], np.full((~fin).sum(), 3e7), "x", color=col, ms=8, mew=2)
    ax.axhline(3e7, color=INK2, lw=0.8, ls=":")
    ax.text(1.05, 3.6e7, "× = never breaks even", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(5e3, 1e8); ax.set_xlabel("chunk c")
    ax.set_ylabel("break-even queries Q* vs IMEX Euler (MPS)")
    ax.set_title(f"When the surrogate pays off (T={T}, as run on MPS)", fontsize=10, color=INK)
    ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig("experiments/inference_cost/figures/break_even.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
