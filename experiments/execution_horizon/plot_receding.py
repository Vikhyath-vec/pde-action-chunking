"""Aggregate receding-horizon results (each run's receding.json) over seeds. Error is the median over test trajectories
at a fraction of the rollout. Seeds where the chunk model itself is unstable are excluded and counted.

  python experiments/execution_horizon/plot_receding.py ks22 --out experiments/execution_horizon/figures/receding_ks22.png"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import SEQ, INK, INK2, style


def load(data, filt):
    rows = {}
    for d in sorted(glob.glob(f"runs/{data}/r*_k*_c*_s*/")):
        name = os.path.basename(d.rstrip("/"))
        if not os.path.exists(f"{d}receding.json") or not re.fullmatch(filt, name):
            continue
        rows.setdefault(re.sub(r"_s\d+$", "", name), []).append(json.load(open(f"{d}receding.json")))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--filter", default=r"r64_k1_c\d+_s\d+")
    p.add_argument("--frac", type=float, default=0.25)
    p.add_argument("--out", default=None)
    p.add_argument("--dt", type=float, default=None)
    a = p.parse_args()
    groups = load(a.data, a.filter)
    if not groups:
        print("no receding results")
        return
    table, trained = {}, {}
    agree, total = 0, 0
    for key, rs in groups.items():
        c = rs[0]["c"]
        T = len(rs[0][f"h{c}"]["median"])
        m = max(1, int(round(a.frac * T)))
        stable = [r for r in rs if r[f"h{c}"]["frac_blow"] <= 0.5]
        modes = [k for k in rs[0] if k.startswith("h") or k == "ens"]
        for mode in modes:
            v = np.array([r[mode]["median"][m - 1] for r in stable if mode in r])
            nb = sum(r[mode]["frac_blow"] > 0.5 for r in rs if mode in r)
            table[(c, mode)] = (v.mean() if len(v) else np.nan, v.std() if len(v) else np.nan, len(v), nb)
        for r in stable:  # does argmin eps(h)/h pick the best executed h (among powers of two tried)?
            hs = [int(k[1:]) for k in r if k.startswith("h") and k[1:].isdigit()]
            best = min(hs, key=lambda h: r[f"h{h}"]["median"][m - 1])
            pred = min(hs, key=lambda h: r["eps_profile"][h - 1] / h)
            agree += best == pred
            total += 1
        trained[c] = table[(c, f"h{c}")]
    cs = sorted({c for c, _ in table})
    print(f"median nRMSE at frame {m} (mean ± std over stable seeds; [n stable, n unstable])")
    for c in cs:
        print(f"c={c:>2}: " + "  ".join(f"{mode}={mu:.4f}±{sd:.4f}[{n},{nb}]" for (cc, mode), (mu, sd, n, nb)
                                         in sorted(table.items(), key=lambda kv: (kv[0][1] == "ens", len(kv[0][1]), kv[0][1])) if cc == c))
    print(f"argmin eps_c(h)/h picks the best h in {agree}/{total} stable models")
    print("matched: c-model executing h vs model trained with c=h:")
    for c in cs:
        for h in cs:
            if h < c and (c, f"h{h}") in table and h in trained:
                print(f"   c={c:>2} exec h={h:>2}: {table[(c, f'h{h}')][0]:.4f}   vs trained c={h:>2}: {trained[h][0]:.4f}")
    if a.out:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for i, c in enumerate(cs):
            hs = sorted(int(mode[1:]) for (cc, mode) in table if cc == c and mode[1:].isdigit())
            mu = [table[(c, f"h{h}")][0] for h in hs]
            sd = [table[(c, f"h{h}")][1] for h in hs]
            ax.errorbar(hs, mu, yerr=sd, fmt="o-", color=SEQ[min(i + 1, len(SEQ) - 1)], lw=2, ms=6, capsize=3,
                        label=f"trained c={c}")
            if (c, "ens") in table:
                ax.plot([c], [table[(c, "ens")][0]], marker="x", color=SEQ[min(i + 1, len(SEQ) - 1)], ms=9, mew=2, ls="none")
        tc = sorted(trained)
        ax.plot(tc, [trained[c][0] for c in tc], ls=":", color=INK2, lw=1.5, label="execute full chunk (h = c)")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("executed frames per call h"); ax.set_ylabel(f"median nRMSE at frame {m}")
        ax.set_title(f"{ {'ks22': 'KS, L = 22', 'heat_nu0.02': 'Heat'}.get(a.data, a.data)}: executing part of each chunk (× = temporal ensembling)", fontsize=10, color=INK)
        ax.legend(fontsize=7, frameon=False); style(ax)
        fig.tight_layout(); fig.savefig(a.out, dpi=300); print("saved", a.out)


if __name__ == "__main__":
    main()
