"""Linear-response decomposition of rollout error (from each run's decompose.json), runs side by side.

  python experiments/error_dynamics/plot_decompose.py out.png runs/ks22/r64_k1_c1_s0 runs/ks22/r64_k1_c8_s0"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, style

out, dirs = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(1, len(dirs), figsize=(4.6 * len(dirs), 3.5), sharey=True)
spec = [("actual", "actual rollout", INK, "-", 2.6), ("lin_learned", "linear response, learned J", CAT[0], "--", 2),
        ("lin_true", "linear response, true PDE J", CAT[1], "-", 2), ("coherent", "coherent Σr (no propagation)", CAT[2], "-", 2),
        ("incoherent", "incoherent √Σ|r|²", CAT[3], "-", 2)]
for ax, d in zip(axes, dirs):
    dec, cfg = json.load(open(f"{d}/decompose.json")), json.load(open(f"{d}/config.json"))
    for key, lab, col, ls, lw in spec:
        if dec.get(key) and dec[key][0] is not None:
            ax.plot(dec["t"], dec[key], color=col, ls=ls, lw=lw, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("rollout time"); ax.set_title(f"c = {cfg['c']}", fontsize=10, color=INK)
    style(ax)
axes[0].set_ylabel("relative error (test mean)")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(out, dpi=300)
print("saved", out)
