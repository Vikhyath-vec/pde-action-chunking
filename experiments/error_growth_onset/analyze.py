"""Does the best chunk length sit where the true PDE starts amplifying the one-step model's error?

Settings: KS (L = 22) at three frame spacings and three viscosities, and the Nikolaevskiy equation. For each,
the time at which the measured error growth first exceeds 1, the best chunk length at two horizons, and
argmin eps_c / c. Needs experiments/error_dynamics/results/error_growth_onset.json.

  python experiments/error_growth_onset/analyze.py"""
import glob, json, os
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK2, style, diverged

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})
# label, run folder, frame spacing, chunk lengths, horizons (time since rollout start), colour
SETTINGS = [("frame spacing 0.25", "ks22", 0.25, (1, 2, 3, 4, 6, 8, 12, 16, 32), (6.25, 12.25), CAT[2]),
            ("frame spacing 0.5", "ks22_st2", 0.5, (1, 2, 3, 4, 6, 8, 16), (6.0, 12.0), CAT[0]),
            ("frame spacing 1", "ks22_st4", 1.0, (1, 2, 3, 4, 8), (6.0, 12.0), CAT[1]),
            ("2.7x faster chaos (nu = 0.375)", "ks22_nu0.375", 0.25, (1, 2, 3, 4, 6, 8, 12, 16), (4.0, 8.0), CAT[4]),
            ("4x faster chaos (nu = 0.25)", "ks22_nu0.25", 0.25, (1, 2, 3, 4, 6, 8, 12, 16), (2.5, 6.25), CAT[6]),
            ("travelling waves (nu = 0.5)", "ks22_nu0.5", 0.25, (1, 2, 3, 4, 6, 8, 12, 16), (6.25, 12.25), CAT[3]),
            ("Nikolaevskiy", "nik50", 0.25, (1, 2, 3, 4, 6, 8, 12, 16), (4.0, 8.0), CAT[5])]


def crossing(growth):
    """First frame s at which growth(s) >= 1, interpolated linearly in log s; None if it never crosses."""
    s = sorted(map(int, growth))
    g = [growth[str(x)] if str(x) in growth else growth[x] for x in s]
    for i in range(1, len(s)):
        if g[i - 1] < 1 <= g[i]:
            f = (1 - g[i - 1]) / (g[i] - g[i - 1])
            return float(np.exp(np.log(s[i - 1]) + f * (np.log(s[i]) - np.log(s[i - 1]))))
    return 0.0 if g and g[0] >= 1 else None


def collect(folder, c, dt, horizons):
    rows = []
    for d in sorted(glob.glob(f"runs/{folder}/r64_k1_c{c}_s[0-9]")):
        if not os.path.exists(f"{d}/eval.npz"):
            continue
        z = np.load(f"{d}/eval.npz"); e = z["err"]
        rows.append(dict(div=diverged(e), eps=float(z["eps"][-1]),
                         err=[float(np.median(e[:, round(t / dt) - 1])) for t in horizons]))
    return rows


def main():
    eg = json.load(open("experiments/error_dynamics/results/error_growth_onset.json"))
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for label, folder, dt, cs, hor, col in SETTINGS:
        gr = [v for k, v in eg.items() if k.startswith(f"runs/{folder}/r64_k1_c1_s")]
        cross = [crossing(v["growth_residual"]) for v in gr]
        rows = {c: collect(folder, c, dt, hor) for c in cs}
        cs = [c for c in cs if rows[c]]
        if not cs:
            continue
        mean = {c: [np.mean([r["err"][j] for r in rows[c] if not r["div"]]) if any(not r["div"] for r in rows[c]) else np.nan
                    for j in range(len(hor))] for c in cs}
        best = [min((c for c in cs if not np.isnan(mean[c][j])), key=lambda c: mean[c][j]) for j in range(len(hor))]
        eps_rule = min(cs, key=lambda c: np.mean([r["eps"] for r in rows[c]]) / c)
        out[label] = dict(folder=folder, dt=dt, crossing_frames=cross, best_c=dict(zip(map(str, hor), best)),
                          argmin_eps_over_c=eps_rule, n={c: len(rows[c]) for c in cs},
                          diverged={c: sum(r["div"] for r in rows[c]) for c in cs}, err={c: mean[c] for c in cs})
        cr = [x for x in cross if x is not None]
        print(f"{label:30s} crossing (frames) {', '.join('never' if x is None else f'{x:.1f}' for x in cross)}"
              f" -> {np.mean(cr) * dt if cr else float('nan'):.2f} time units | best c at t={hor}: {best}"
              f" ({[b * dt for b in best]} time units) | argmin eps_c/c {eps_rule} | diverged "
              + " ".join(f"{c}:{out[label]['diverged'][c]}/{len(rows[c])}" for c in cs))
        for j, t in enumerate(hor):
            print("      t=%g: " % t + " ".join(f"{c}:{mean[c][j]:.4f}" for c in cs))
        if gr:
            s = sorted(int(k) for k in gr[0]["growth_residual"])
            g = np.mean([[v["growth_residual"][str(x)] for x in s] for v in gr], 0)
            axes[0].plot(np.array(s) * dt, g, "s-" if folder == "nik50" else "o-", ms=3, lw=1.5, color=col, label=label)
        j = 1 if folder != "ks22_nu0.25" else 0  # panel (b): the later horizon, except t = 2.5 for the 4x faster chaos
        ok = [c for c in cs if not np.isnan(mean[c][j])]
        axes[1].plot(np.array(ok) * dt, [mean[c][j] / mean[1][j] for c in ok], "s-" if folder == "nik50" else "o-", ms=3, lw=1.5, color=col, label=label)
    axes[0].axhline(1, color=INK2, ls="--", lw=1)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("time the model's error is carried by the true PDE")
    axes[0].set_ylabel("growth of the one-step model's error")
    axes[0].set_title("(a) When the PDE starts amplifying the error", loc="left")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("chunk duration (frames per call x frame spacing)")
    axes[1].set_ylabel("rollout error / one-step rollout error")
    axes[1].set_title("(b) Rollout error by chunk duration", loc="left")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for ax, yt in ((axes[0], (0.6, 0.8, 1, 1.5, 2, 3, 4, 6)), (axes[1], (0.4, 0.6, 0.8, 1, 1.5, 2, 3, 4))):
        ax.set_xticks((0.25, 0.5, 1, 2, 4, 8)); ax.set_yticks(yt)
        for a_ in (ax.xaxis, ax.yaxis):
            a_.set_major_formatter(plain); a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
        style(ax)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig("experiments/error_growth_onset/figures/onset.png", dpi=300)
    json.dump(out, open("experiments/error_growth_onset/results/onset.json", "w"), indent=1, default=str)
    print("saved experiments/error_growth_onset/figures/onset.png")


if __name__ == "__main__":
    main()
