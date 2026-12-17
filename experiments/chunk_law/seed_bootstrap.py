"""How robust is the best chunk length to the choice of seeds? Resamples the stable seeds of every chunk length
4000 times and records how often each chunk length comes out best (KdV-Burgers sweep and KS L = 22 variants).

  python experiments/chunk_law/seed_bootstrap.py"""
import glob, json, os
import numpy as np
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import diverged

B = 4000


def seed_errors(pattern, idx):
    out = []
    for d in sorted(glob.glob(pattern)):
        if os.path.exists(f"{d}/eval.npz"):
            e = np.load(f"{d}/eval.npz")["err"]
            if not diverged(e):
                out.append(float(np.median(e[:, idx])))
    return out


def bootstrap(errs, rng):
    cs = [c for c in errs if errs[c]]
    wins = {c: 0 for c in cs}
    for _ in range(B):
        m = {c: np.mean(rng.choice(errs[c], len(errs[c]))) for c in cs}
        wins[min(m, key=m.get)] += 1
    best = min(cs, key=lambda c: np.mean(errs[c]))
    return dict(best=best, freq={c: wins[c] / B for c in cs}, n={c: len(errs[c]) for c in cs},
                mean={c: float(np.mean(errs[c])) for c in cs})


def main():
    rng = np.random.default_rng(0)
    out = {}
    for nu, t in [("0", 10.0), ("0.001", 10.0), ("0.003", 10.0), ("0.01", 10.0), ("0.03", 10.0), ("0.1", 4.5)]:
        idx = round(t / 0.1) - 1
        errs = {c: seed_errors(f"runs/kdvb_nu{nu}/r64_k1_c{c}_s[0-9]", idx) for c in (1, 2, 4, 8, 16)}
        out[f"kdvb nu={nu}"] = bootstrap(errs, rng)
    for nu in ("0", "0.001", "0.003", "0.01", "0.03", "0.1"):
        errs = {c: seed_errors(f"runs/kdvb_nu{nu}/r64_k1_c{c}_s[0-9]", 44) for c in (1, 2, 4, 8, 16)}
        out[f"kdvb t=4.5 nu={nu}"] = bootstrap(errs, rng)
    for label, tag in [("KS width 64", ""), ("KS width 32", "_w32"), ("KS width 128", "_w128"), ("KS 128 trajectories", "_n128")]:
        idx = round(12.25 / 0.25) - 1
        errs = {c: seed_errors(f"runs/ks22/r64_k1_c{c}{tag}_s[0-9]", idx) for c in (1, 2, 4, 8, 16, 32)}
        out[label] = bootstrap(errs, rng)
    for k, v in out.items():
        runner = sorted(((f, c) for c, f in v["freq"].items() if c != v["best"]), reverse=True)[:2]
        print(f"{k:22s} best {v['best']:2d} in {100 * v['freq'][v['best']]:.0f}%  (next: " +
              ", ".join(f"{c}: {100 * f:.0f}%" for f, c in runner if f > 0) + ")  n per c: " +
              " ".join(f"{c}:{n}" for c, n in v["n"].items()))
    json.dump(out, open("experiments/chunk_law/results/seed_bootstrap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
