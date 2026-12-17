"""A parameter-free chunk law: predict rollout error vs chunk length from two measured ingredients.

  e_j     the c-frame model's teacher-forced error at each call of the rollout schedule (from the true state)
  G_c(s)  how much the true PDE grows that model's residual over s frames (error_dynamics/results/error_growth_long.json)

Absolute error at rollout frame N:
  law          A(N) = e_{j*}[i] + sum_{j<j*} e_j[c] * G_c(N - (j+1) c)
  no damping   the same with G = 1
  no memory    only the current call's error e_{j*}[i]

  python experiments/chunk_law/law.py"""
import glob, json, os
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import diverged
from eval.dynamics import load_run

torch.set_num_threads(3)
KDV_N = (25, 45, 99, 189)
CASES = [("kdvb_nu0", (1, 2, 4, 8, 16), KDV_N), ("kdvb_nu0.001", (1, 2, 4, 8, 16), KDV_N),
         ("kdvb_nu0.003", (1, 2, 4, 8, 16), KDV_N), ("kdvb_nu0.01", (1, 2, 4, 8, 16), KDV_N),
         ("kdvb_nu0.03", (1, 2, 4, 8, 16), KDV_N), ("kdvb_nu0.1", (1, 2, 4, 8, 16), (25, 45)),
         ("ks22", (1, 2, 4, 8, 16, 32), (19, 49, 99)), ("heat_nu0.02", (1, 2, 4, 8, 16, 32), (45, 99, 189))]
MODES = ("meas", "law", "no_damping", "no_memory")


def growth_fn(row):
    s = np.array([0] + sorted(int(k) for k in row["growth_residual"]))
    g = np.log(np.array([1.0] + [row["growth_residual"][str(k)] for k in s[1:]]))
    rate = (g[-1] - g[-2]) / (s[-1] - s[-2])
    return lambda x: np.exp(np.interp(x, s, g) + rate * max(x - s[-1], 0))


@torch.no_grad()
def call_errors(model, u, t0, c):
    """Absolute teacher-forced error ||g(u_t)_i - u_{t+i}|| for every call t = t0 + j c: (J, c, B), NaN past the end."""
    B, F, S = u.shape
    ts = list(range(t0, F - 1, c))
    X = torch.stack([u[:, t] for t in ts]).flatten(0, 1)[:, None]  # (J*B, 1, S)
    P = torch.cat([model(X[i:i + 4096]) for i in range(0, len(X), 4096)]).view(len(ts), B, c, S)
    out = torch.full((len(ts), c, B), float("nan"))
    for j, t in enumerate(ts):
        m = min(c, F - 1 - t)
        out[j, :m] = (P[j, :, :m] - u[:, t + 1:t + 1 + m]).norm(dim=-1).T
    return out.numpy()


def law(E, G, c, N):
    """E: (J, c, B) call errors. Returns the three predicted absolute errors at rollout frame N, each (B,)."""
    js = int(np.ceil(N / c)) - 1
    i = N - js * c
    cur = E[js, i - 1]
    past = [E[j, c - 1] for j in range(js)]
    return (cur + sum(p * G(N - (j + 1) * c) for j, p in enumerate(past)),
            cur + sum(past), cur)


def measured(data, c, N):
    v = []
    for d in sorted(glob.glob(f"runs/{data}/r64_k1_c{c}_s[0-9]")):
        if os.path.exists(f"{d}/eval.npz"):
            e = np.load(f"{d}/eval.npz")["err"]
            if not diverged(e) and N - 1 < e.shape[1]:
                v.append(np.median(e[:, N - 1]))
    return float(np.mean(v)) if v else np.nan


def main():
    eg = json.load(open("experiments/error_dynamics/results/error_growth_long.json"))
    out = {}
    for data, cs, Ns in CASES:
        full = torch.load(f"data/{data}.pt")["test"].float()
        rows = {}
        for c in cs:
            k = f"runs/{data}/r64_k1_c{c}_s0"
            seeds = [d for d in sorted(glob.glob(f"runs/{data}/r64_k1_c{c}_s[0-2]")) if os.path.exists(f"{d}/model.pt")]
            if k not in eg or not seeds:
                continue
            G = growth_fn(eg[k])
            preds = {N: [] for N in Ns}
            for d in seeds:
                model, cfg = load_run(d, "cpu")
                u = full[..., :: full.shape[-1] // cfg["S"]]
                t0 = cfg["t0"]
                E = call_errors(model, u, t0, c)
                n = u.norm(dim=-1).numpy()  # (B, F)
                for N in Ns:
                    preds[N].append([np.median(p / n[:, t0 + N]) for p in law(E, G, c, N)])
            rows[c] = {N: dict(meas=measured(data, c, N), **dict(zip(MODES[1:], np.mean(preds[N], 0)))) for N in Ns}
        out[data] = {}
        print(f"\n{data}", flush=True)
        for N in Ns:
            cs_ok = [c for c in rows if np.isfinite(rows[c][N]["meas"])]
            best = {m: min(cs_ok, key=lambda c: rows[c][N][m]) for m in MODES}
            rel = {m: [rows[c][N][m] / rows[1][N][m] for c in cs_ok] for m in MODES}
            out[data][N] = dict(best=best, rel=rel, cs=cs_ok, raw={c: rows[c][N] for c in cs_ok})
            print(f"  frame {N}: best c measured {best['meas']}, law {best['law']}, no damping {best['no_damping']}, "
                  f"no memory {best['no_memory']}")
            for m in MODES:
                print(f"    {m:10s} " + " ".join(f"{c}:{rows[c][N][m]:.4f}" for c in cs_ok) + "   rel: " +
                      " ".join(f"{r:.2f}" for r in rel[m]))
        json.dump(out, open("experiments/chunk_law/results/law.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
