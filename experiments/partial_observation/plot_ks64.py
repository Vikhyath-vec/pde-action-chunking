"""KS (L = 64): memory, chunking and resolution, and history models trained with input noise.
Left: survival time vs resolution. Middle: memory gain under teacher forcing vs in rollout. Right: input noise.

  python experiments/partial_observation/plot_ks64.py"""
import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style, diverged

DT, RES = 0.25, (16, 32, 64)


def stats(res, k, c, tag=""):
    out = []
    for d in sorted(glob.glob(f"runs/ks64/r{res}_k{k}_c{c}{'_' + tag if tag else ''}_s[0-9]")):
        if not os.path.exists(f"{d}/eval.npz"):
            continue
        z = np.load(f"{d}/eval.npz")
        e = z["err"]
        t = (np.arange(e.shape[1]) + 1) * DT
        surv = np.median([t[np.argmax(r > 0.5)] if (r > 0.5).any() else t[-1] for r in e])
        part = ((~np.isfinite(e)) | (e > 3)).any(1).mean()
        out.append(dict(surv=surv, eps=float(z["eps"][-1]), e2=np.median(e[:, round(2.5 / DT) - 1]),
                        e10=np.median(e[:, round(10 / DT) - 1]), div=diverged(e), part=part))
    return out


def agg(rows, key):
    v = np.array([r[key] for r in rows])
    return v.mean(), v.std()


def table():
    groups = [(r, k, c, "") for r in RES for k in (1, 4) for c in (1, 8)] + \
             [(r, k, 1, tag) for r in (16, 32) for k, tag in ((1, "noise01"), (4, "noise01"), (4, "noise03"))]
    print(f"{'config':22s} {'n':>2s} {'survival':>13s} {'nRMSE t=2.5':>15s} {'nRMSE t=10':>15s} {'eps':>9s}  blow-ups")
    for r, k, c, tag in groups:
        rows = stats(r, k, c, tag)
        if not rows:
            continue
        s, e2, e10, ep = (agg(rows, q) for q in ("surv", "e2", "e10", "eps"))
        print(f"r{r}_k{k}_c{c}{'_' + tag if tag else '':9s} {len(rows):2d} {s[0]:6.2f} ± {s[1]:4.2f} {e2[0]:7.4f} ± {e2[1]:.4f} "
              f"{e10[0]:7.4f} ± {e10[1]:.4f} {ep[0]:9.2e}  {sum(q['div'] for q in rows)}/{len(rows)} (max partial {max(q['part'] for q in rows):.2f})")


def figure(out="experiments/partial_observation/figures/ks64.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    ax = axes[0]
    for j, (k, c) in enumerate(((1, 1), (4, 1), (1, 8), (4, 8))):
        m = [agg(stats(r, k, c), "surv") for r in RES]
        ax.errorbar(RES, [q[0] for q in m], yerr=[q[1] for q in m], fmt="o-" if k == 1 else "s--", lw=2, ms=6, capsize=3,
                    color=[CAT[0], CAT[0], CAT[2], CAT[2]][j], label=f"k={k}, c={c}")
    ax.set_xscale("log", base=2); ax.set_xticks(RES); ax.set_xticklabels([str(r) for r in RES])
    ax.set_yscale("log"); ax.set_yticks([3, 5, 10, 20, 40]); ax.set_yticklabels(["3", "5", "10", "20", "40"])
    ax.set_xlabel("observed resolution (points)"); ax.set_ylabel("survival time (nRMSE < 0.5)")
    ax.set_title("KS L=64: survival vs resolution (3 seeds)", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    ax = axes[1]
    x = np.arange(len(RES))
    for j, c in enumerate((1, 8)):
        tf = [agg(stats(r, 1, c), "eps")[0] / agg(stats(r, 4, c), "eps")[0] for r in RES]
        ro = [agg(stats(r, 4, c), "surv")[0] / agg(stats(r, 1, c), "surv")[0] for r in RES]
        ax.bar(x + (j - 0.5) * 0.4 - 0.1, tf, width=0.18, color=[CAT[0], CAT[2]][j], alpha=0.45, label=f"c={c}: teacher-forced (ε ratio)")
        ax.bar(x + (j - 0.5) * 0.4 + 0.1, ro, width=0.18, color=[CAT[0], CAT[2]][j], label=f"c={c}: rollout (survival ratio)")
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"res {r}" for r in RES]); ax.set_yscale("log", base=2)
    ax.set_yticks([0.75, 1, 1.5, 2, 4, 8, 12]); ax.set_yticklabels(["0.75", "1", "1.5", "2", "4", "8", "12"])
    ax.set_ylabel("memory gain, k=4 vs k=1 (>1 = helps)")
    ax.set_title("Memory: teacher forcing vs rollout", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    ax = axes[2]
    variants = (("k=1", 1, ""), ("k=1\nnoise .01", 1, "noise01"), ("k=4", 4, ""), ("k=4\nnoise .01", 4, "noise01"), ("k=4\nnoise .03", 4, "noise03"))
    for j, r in enumerate((16, 32)):
        ref = agg(stats(r, 1, 1), "surv")[0]
        m = [agg(stats(r, k, 1, tag), "surv") for _, k, tag in variants]
        xx = np.arange(len(variants)) + (j - 0.5) * 0.36
        ax.bar(xx, [q[0] / ref for q in m], yerr=[q[1] / ref for q in m], width=0.34, capsize=3, color=[CAT[1], CAT[6]][j],
               label=f"res {r} (k=1 survives {ref:.1f})")
    ax.axhline(1, color=INK2, lw=0.8); ax.set_ylim(0.6, 1.6)
    ax.set_xticks(np.arange(len(variants))); ax.set_xticklabels([v[0] for v in variants], fontsize=8)
    ax.set_ylabel("survival relative to k=1, no noise")
    ax.set_title("History trained with input noise (c=1)", fontsize=10, color=INK); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    table()
    figure()
