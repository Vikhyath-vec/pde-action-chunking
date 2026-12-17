"""The chunk law by training budget on KdV-Burgers (viscosity 0.1) and heat.

  python experiments/error_dynamics/error_growth.py runs/kdvb_nu0.1/r64_k1_c{1,4,16}_{long,b64k}_s0 runs/heat_nu0.02/r64_k1_c{1,8,16}_{long,b64k}_s0 \
      --frames 1,2,4,8,16,32,64 --threads 2 --out experiments/error_dynamics/results/error_growth_budget.json
  python experiments/chunk_law/law_by_budget.py"""
import sys
import json
import glob
import numpy as np, torch
sys.path[:0] = ["src", "experiments"]
from chunk_law.law import growth_fn, call_errors, law
from eval.dynamics import load_run

eg = json.load(open("experiments/error_dynamics/results/error_growth_long.json")); eg.update(json.load(open("experiments/error_dynamics/results/error_growth_budget.json")))
out = {}
for data, cs, Ns in (("kdvb_nu0.1", (1, 4, 16), (25, 45)), ("heat_nu0.02", (1, 8, 16), (99, 189))):
    full = torch.load(f"data/{data}.pt")["test"].float()
    for tag in ("", "_long", "_b64k"):
        rows = {}
        for c in cs:
            G = growth_fn(eg[f"runs/{data}/r64_k1_c{c}{tag}_s0"])
            preds = {N: [] for N in Ns}; meas = {N: [] for N in Ns}
            for d in sorted(glob.glob(f"runs/{data}/r64_k1_c{c}{tag}_s[0-2]")):
                model, cfg = load_run(d, "cpu")
                u = full[..., :: full.shape[-1] // cfg["S"]]
                E = call_errors(model, u, cfg["t0"], c); n = u.norm(dim=-1).numpy()
                e = np.load(f"{d}/eval.npz")["err"]
                for N in Ns:
                    preds[N].append([np.median(p / n[:, cfg["t0"] + N]) for p in law(E, G, c, N)])
                    meas[N].append(np.median(e[:, N - 1]))
            rows[c] = {N: dict(meas=float(np.mean(meas[N])), **dict(zip(("law", "no_damping", "no_memory"), map(float, np.mean(preds[N], 0))))) for N in Ns}
        for N in Ns:
            line = f"{data:12s} {tag or '_4k':6s} N={N:3d}"
            for m in ("meas", "law", "no_damping", "no_memory"):
                rel = [rows[c][N][m] / rows[1][N][m] for c in cs]
                best = cs[int(np.argmin([rows[c][N][m] for c in cs]))]
                line += f" | {m}: " + " ".join(f"{r:.2f}" for r in rel) + f" best {best}"
            print(line)
            out[f"{data}{tag or '_4k'} N={N}"] = rows
json.dump(out, open("experiments/chunk_law/results/law_by_budget.json", "w"), indent=1, default=float)
