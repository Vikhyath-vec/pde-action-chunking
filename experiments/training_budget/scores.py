"""Score every setting at its base budget (4k steps) and at the longer budgets, with the same seeds where possible.
Ratios are of seed means of the per-seed median over test trajectories.

  python experiments/training_budget/scores.py"""
import glob, json, os
import numpy as np
from scipy.stats import mannwhitneyu
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import diverged

OUT = {}


def runs(pattern):
    return [d for d in sorted(glob.glob(pattern)) if os.path.exists(f"{d}/eval.npz")]


def score(d, kind, dt=None, t=None):
    z = np.load(f"{d}/eval.npz")
    e = z["err"]
    if kind == "at":
        v = float(np.median(e[:, round(t / dt) - 1]))
    elif kind == "rollmean":
        v = float(np.median(e.mean(1)))
    return dict(v=v, eps=float(z["eps"][-1]), div=bool(diverged(e)))


def group(pattern, kind, dt=None, t=None, stable_only=False):
    rows = [score(d, kind, dt, t) for d in runs(pattern)]
    use = [r for r in rows if not (stable_only and r["div"])]
    if not use:
        return None
    v = [r["v"] for r in use]
    return dict(n=len(rows), n_used=len(use), div=sum(r["div"] for r in rows), vals=v, mean=float(np.mean(v)),
                std=float(np.std(v)), eps=float(np.mean([r["eps"] for r in rows])))


def p(a, b):
    if a is None or b is None or min(len(a["vals"]), len(b["vals"])) < 2:
        return float("nan")
    return float(mannwhitneyu(a["vals"], b["vals"]).pvalue)


def chunk_table(name, folder, cs, kind, dt, t, budgets, stable_only=False, res=64):
    """Rows: budget; columns: chunk lengths. Prints error, ratio to one-step, eps_c/eps_1 and the p-value vs one-step."""
    print(f"\n=== {name}  ({'error at t=' + str(t) if kind == 'at' else 'mean error over the rollout'})")
    out = {}
    for label, tag, seeds in budgets:
        g = {c: group(f"runs/{folder}/r{res}_k1_c{c}{tag}_s{seeds}", kind, dt, t, stable_only) for c in cs}
        g = {c: v for c, v in g.items() if v is not None}
        if 1 not in g:
            print(f"  {label}: no one-step runs yet"); continue
        row = {}
        for c, v in g.items():
            row[c] = dict(v, rel=v["mean"] / g[1]["mean"], eps_ratio=v["eps"] / g[1]["eps"], p_vs_1=p(g[1], v))
        out[label] = row
        best = min(row, key=lambda c: row[c]["mean"])
        print(f"  {label:>10s}: " + "  ".join(
            f"c={c}: {r['mean']:.3g}±{r['std']:.2g} ({r['rel']:.2f}x, eps {r['eps_ratio']:.1f}, p {r['p_vs_1']:.2g}, n {r['n_used']}/{r['n']}"
            f"{', div ' + str(r['div']) if r['div'] else ''})" for c, r in row.items()) + f"   best c={best}")
    OUT[name] = out


def grid_table(name, folder, configs, kind, dt, t, budgets):
    """Configs are (res, k, c). Prints errors and the chunk and memory gains per resolution."""
    print(f"\n=== {name}  ({'error at t=' + str(t) if kind == 'at' else 'mean error over the rollout'})")
    out = {}
    for label, tag, seeds in budgets:
        g = {cfg: group(f"runs/{folder}/r{cfg[0]}_k{cfg[1]}_c{cfg[2]}{tag}_s{seeds}", kind, dt, t) for cfg in configs}
        g = {cfg: v for cfg, v in g.items() if v is not None}
        out[label] = {f"r{r}_k{k}_c{c}": v for (r, k, c), v in g.items()}
        for r in sorted({cfg[0] for cfg in g}):
            base = g.get((r, 1, 1))
            if base is None:
                continue
            parts = []
            for (rr, k, c), v in g.items():
                if rr != r:
                    continue
                parts.append(f"k={k},c={c}: {v['mean']:.3g}±{v['std']:.2g} (gain {base['mean'] / v['mean']:.2f}x, p {p(base, v):.2g}, "
                             f"eps {v['eps']:.2e}{', div ' + str(v['div']) + '/' + str(v['n']) if v['div'] else ''})")
            print(f"  {label:>4s}, {r} points: " + "  ".join(parts))
    OUT[name] = out


if __name__ == "__main__":
    B4, B16 = ("4k", "", "[0-2]"), ("16k", "_long", "[0-2]")
    B64 = ("64k", "_b64k", "[0-2]")
    B256 = ("256k", "_b256k", "[0-2]")
    B64s = ("64k, 7 seeds", "_b64k", "[0-6]")
    B64m = ("64k, Modal", "_b64k", "[7-9]")  # platform control
    chunk_table("heat", "heat_nu0.02", (1, 4, 8, 16, 32), "at", 0.1, 19.7, (B4, B16, B64, B64s, B64m, B256))
    chunk_table("KdV-Burgers nu=0.1", "kdvb_nu0.1", (1, 2, 4, 8, 16), "at", 0.1, 4.5,
                (("4k, 10 seeds", "", "[0-9]"), B4, B16, B64, B64s, B64m, B256))
    chunk_table("KdV-Burgers nu=0.03, 5 seeds", "kdvb_nu0.03", (1, 2, 4, 8), "at", 0.1, 4.5,
                (("4k", "", "[0-4]"), ("16k", "_long", "[0-4]")))
    chunk_table("KdV-Burgers nu=0.03, 5 seeds, t=10", "kdvb_nu0.03", (1, 2, 4, 8), "at", 0.1, 10.0,
                (("4k", "", "[0-4]"), ("16k", "_long", "[0-4]")))
    grid_table("Burgers, coarse grids", "burgers",
               ((16, 1, 1), (16, 1, 16), (16, 4, 1), (32, 1, 1), (32, 1, 4), (32, 1, 16), (32, 4, 1)),
               "rollmean", None, None, (B4, B16, B64, B256))
    grid_table("KS L=64, coarse grids", "ks64", ((16, 1, 1), (16, 1, 8), (16, 4, 1), (16, 4, 8), (32, 1, 1), (32, 1, 8)),
               "at", 0.25, 2.5, (B4, B16, B64, B256))
    grid_table("KS L=64, coarse grids, t=10", "ks64", ((16, 1, 1), (16, 1, 8), (16, 4, 1), (16, 4, 8), (32, 1, 1), (32, 1, 8)),
               "at", 0.25, 10.0, (B4, B16, B64, B256))
    for t in (12.25, 24.0):
        chunk_table(f"KS L=22, t={t}", "ks22", (1, 2, 4, 8, 16), "at", 0.25, t,
                    (("4k, 10 seeds", "", "[0-9]"), ("4k", "", "[0-2]"), ("32k", "_b32k", "[0-2]"), ("256k", "_b256k", "[0-2]")),
                    stable_only=True)
    json.dump(OUT, open("experiments/training_budget/results/scores.json", "w"), indent=1, default=str)
    print("\nsaved experiments/training_budget/results/scores.json")
