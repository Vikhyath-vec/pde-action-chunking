"""How many one-step calls' worth of error a chunk saves. With per-call error eps_c and the one-step model's error growth
G(s) under the true PDE, the error of c frames per call relative to one-step at frame N is (eps_c / eps_1) / n_c with

    n_c = sum_{m<N} G(m) / sum_{m<N/c} G(m c).

  python experiments/chunk_law/calls_saved.py"""
import glob, json, sys
import numpy as np
sys.path[:0] = ["src", "experiments"]
from chunk_law.law import growth_fn
from training_budget.scores import score

eg = json.load(open("experiments/error_dynamics/results/error_growth_long.json")); eg.update(json.load(open("experiments/error_dynamics/results/error_growth_budget.json")))
CASES = [("KdV-Burgers nu=0.1", "kdvb_nu0.1", 0.1, 4.5, (4, 16), ("4k", ""), ("16k", "_long"), ("64k", "_b64k")),
         ("heat", "heat_nu0.02", 0.1, 18.9, (8, 16), ("4k", ""), ("16k", "_long"), ("64k", "_b64k")),
         ("KS L=22", "ks22", 0.25, 12.0, (8,), ("4k", ""), ("256k", "_b256k"))]


def mean_eps(pat):
    return float(np.mean([np.load(f"{d}/eval.npz")["eps"][-1] for d in sorted(glob.glob(pat))]))


def mean_err(pat, dt, t, stable):
    v = [score(d, "at", dt, t) for d in sorted(glob.glob(pat))]
    return float(np.mean([r["v"] for r in v if not (stable and r["div"])]))


out = []
for name, data, dt, t, cs, *budgets in CASES:
    N = round(t / dt)
    for label, tag in budgets:
        G = growth_fn(eg[f"runs/{data}/r64_k1_c1{tag}_s0"])
        S1 = sum(G(m) for m in range(N))
        for c in cs:
            n_c = S1 / sum(G(m * c) for m in range(N // c))
            pat = lambda cc: f"runs/{data}/r64_k1_c{cc}{tag}_s[0-2]"
            er = mean_eps(pat(c)) / mean_eps(pat(1))
            mr = mean_err(pat(c), dt, t, data == "ks22") / mean_err(pat(1), dt, t, data == "ks22")
            row = dict(setting=name, steps=label, c=c, t=t, frames_survived=S1, n_c=n_c, eps_ratio=er,
                       predicted=er / n_c, measured=mr)
            out.append(row)
            print(f"{name:20s} {label:5s} c={c:2d} t={t}: residual survives {S1:5.1f} frames | calls saved {n_c:5.2f} | "
                  f"eps_c/eps_1 {er:5.2f} | predicted {er / n_c:4.2f} measured {mr:4.2f}")
json.dump(out, open("experiments/chunk_law/results/calls_saved.json", "w"), indent=1)
