"""Setup and query cost of the surrogates vs classical solvers, and the number of queries needed to break even.

  S   = time to generate the training data + training time
  c_N = median time of one surrogate query; c_C = same for the fastest classical solver at least as accurate
  Q*  = S / (c_C - c_N)  (infinite if the surrogate is never cheaper)

A query maps the 64-point state at frame t0 to the field at horizon T. Classical solvers: ETDRK4 and first-order
IMEX Euler. Costs are reported on CPU (1 thread), on the local GPU and batched.

  python experiments/inference_cost/break_even.py ks22"""
import argparse, glob, json, os, time
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import FFNO1d, rollout
from data.pde1d import ETDRK4, IMEXEuler, fourier_resample, ic_grf
from train.train1d import get_args, load_data

HORIZONS = (8.0, 16.0, 24.0)


def median_seconds(fn, sync=None, warmup=1, repeats=5):
    for _ in range(warmup):
        fn()
    s = []
    for _ in range(repeats):
        if sync: sync()
        t = time.perf_counter(); fn()
        if sync: sync()
        s.append(time.perf_counter() - t)
    return float(np.median(s))


def per_ic_cost(fn_of_ic, ics, sync=None):
    return float(np.median([median_seconds(lambda u=u: fn_of_ic(u), sync) for u in ics]))


def rel_l2(p, y):
    return (p - y).norm(dim=-1) / y.norm(dim=-1)


def classical(meta, test, t0, dt):
    """Error and single-query cost of the classical solvers."""
    cands = [("ETDRK4", nx, h) for nx in (16, 32, 64) for h in (0.25, 0.125, 0.05, 0.0125)] + \
            [("IMEX-Euler", nx, h) for nx in (32, 64) for h in (0.05, 0.01, 0.005, 0.001)]
    S = test.shape[-1]
    u0 = test[:, t0].double()
    rows = []
    for method, nx, h in cands:
        cls = ETDRK4 if method == "ETDRK4" else IMEXEuler
        solver = cls(meta["pde"], nx, meta["Lx"], meta["nu"], h)

        def query(u, T):
            out = solver.evolve(fourier_resample(u, nx), T, 1)[:, -1]
            return fourier_resample(out, S)
        row = dict(method=method, nx=nx, h=h)
        for T in HORIZONS:
            y = test[:, t0 + round(T / dt)].double()
            with torch.no_grad():
                p = query(u0, T)
            e = rel_l2(p, y)
            row[f"err_mean@{T:g}"] = float(e.mean()) if torch.isfinite(e).all() else float("inf")
            row[f"cost@{T:g}"] = per_ic_cost(lambda u, T=T: query(u[None], T), u0[:5])
            row[f"costb@{T:g}"] = median_seconds(lambda T=T: query(u0, T), repeats=3) / len(u0)  # batched, per query
        rows.append(row)
        print(f"  {method:10s} nx={nx:<3} h={h:<7}: " + "  ".join(
            f"T={T:g} err {row[f'err_mean@{T:g}']:.2e} cost {row[f'cost@{T:g}'] * 1e3:.2f}ms" for T in HORIZONS), flush=True)
    return rows


def label_seconds(meta, n_train):
    """Re-time generation of the training trajectories on CPU, 1 thread."""
    gen = torch.Generator().manual_seed(0)
    u0 = ic_grf(n_train, meta["nx"], meta["Lx"], gen, alpha=meta["grf_alpha"], kmax=meta["grf_kmax"])
    solver = ETDRK4(meta["pde"], meta["nx"], meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
    t = time.perf_counter()
    solver.evolve(u0, meta["dt"], round((meta["T"] + meta["warmup"]) / meta["dt"]))
    return time.perf_counter() - t


def train_step_seconds(cfg, device, n=10):
    model = FFNO1d(k=cfg["k"], c=cfg["c"], S=cfg["S"], h=cfg["h"], modes=cfg["modes"], n_layers=cfg["n_layers"],
                   scale=cfg["scale"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(cfg["bs"], cfg["k"], cfg["S"], device=device)
    y = torch.randn(cfg["bs"], cfg["c"], cfg["S"], device=device)
    sync = torch.mps.synchronize if device == "mps" else None

    def step():
        l = ((model(x) - y).norm(dim=-1) / y.norm(dim=-1)).mean()
        opt.zero_grad(); l.backward(); opt.step()
    return median_seconds(step, sync, warmup=3, repeats=n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", default="ks22")
    a = p.parse_args()
    torch.set_num_threads(1)
    runs = sorted(d for d in glob.glob(f"runs/{a.data}/r64_k1_c*_s*/") if os.path.exists(f"{d}model.pt"))
    _, cfg0 = load_run(runs[0], "cpu")
    targs = get_args([f"--{kk}={vv}" for kk, vv in cfg0.items() if kk in ("data", "res", "obs", "stride")])
    train, test, meta = load_data(targs)
    t0, dt = cfg0["t0"], cfg0["dt"]
    print("classical candidates (CPU, 1 thread, single query):", flush=True)
    cand = classical(meta, test, t0, dt)
    lab = label_seconds(meta, train.shape[0])
    print(f"training-label generation ({train.shape[0]} trajectories, CPU 1 thread): {lab:.1f}s", flush=True)
    step_cache, rows = {}, []
    for rd in runs:
        model_cpu, cfg = load_run(rd, "cpu")
        c, steps = cfg["c"], cfg["steps"]
        if c not in step_cache:
            step_cache[c] = dict(cpu1=train_step_seconds(cfg, "cpu"), mps=train_step_seconds(cfg, "mps"))
        e = np.load(f"{rd}eval.npz")["err"]
        model_mps, _ = load_run(rd, "mps")
        row = dict(run=os.path.basename(rd.rstrip("/")), c=c, steps=steps, seed=cfg["seed"],
                   last_only=cfg.get("loss_last_only", False),
                   S_cpu1=lab + steps * step_cache[c]["cpu1"], S_mps=lab + steps * step_cache[c]["mps"])
        for T in HORIZONS:
            m = round(T / dt)
            row[f"err_mean@{T:g}"] = float(e[:, m - 1].mean())
            row[f"err_median@{T:g}"] = float(np.median(e[:, m - 1]))
            ics = test[:5, t0:t0 + 1]
            with torch.no_grad():
                row[f"cN_cpu1@{T:g}"] = per_ic_cost(lambda u: rollout(model_cpu, u[None], m, 1, c), ics)
                icm = ics.to("mps")
                row[f"cN_mps@{T:g}"] = per_ic_cost(lambda u: rollout(model_mps, u[None], m, 1, c), icm, torch.mps.synchronize)
                batch = test[:, t0:t0 + 1].to("mps")
                row[f"cN_mpsb@{T:g}"] = median_seconds(lambda: rollout(model_mps, batch, m, 1, c), torch.mps.synchronize) / len(batch)
            for fam in ("ETDRK4", "IMEX-Euler"):
                ff = [r for r in cand if r["method"] == fam and r[f"err_mean@{T:g}"] <= row[f"err_mean@{T:g}"]]
                b = min(ff, key=lambda r: r[f"cost@{T:g}"]) if ff else None
                cf = b[f"cost@{T:g}"] if b else float("nan")
                row[f"cC_{fam}@{T:g}"] = cf
                row[f"Qstar_cpu1_{fam}@{T:g}"] = row["S_cpu1"] / (cf - row[f"cN_cpu1@{T:g}"]) if (b and cf > row[f"cN_cpu1@{T:g}"]) else float("inf")
            feas = [r for r in cand if r[f"err_mean@{T:g}"] <= row[f"err_mean@{T:g}"]]
            best = min(feas, key=lambda r: r[f"cost@{T:g}"]) if feas else None
            row[f"solver@{T:g}"] = f"{best['method']} nx={best['nx']} h={best['h']}" if best else None
            cC = best[f"cost@{T:g}"] if best else float("nan")
            row[f"cC@{T:g}"] = cC
            # batched accounting: cheapest feasible solver when it too runs 128 queries per batch
            bestb = min(feas, key=lambda r: r[f"costb@{T:g}"]) if feas else None
            cCb = bestb[f"costb@{T:g}"] if bestb else float("nan")
            row[f"cCb@{T:g}"] = cCb
            for acc, S, cN, cc in (("cpu1", row["S_cpu1"], row[f"cN_cpu1@{T:g}"], cC),
                                   ("mps", row["S_mps"], row[f"cN_mps@{T:g}"], cC),
                                   ("batched", row["S_mps"], row[f"cN_mpsb@{T:g}"], cCb)):
                row[f"Qstar_{acc}@{T:g}"] = S / (cc - cN) if (feas and cc > cN) else float("inf")
        rows.append(row)
        print(f"{row['run']}: " + " | ".join(
            f"T={T:g} err {row[f'err_mean@{T:g}']:.4f} cN {row[f'cN_cpu1@{T:g}'] * 1e3:.1f}ms cC {row[f'cC@{T:g}'] * 1e3:.2f}ms "
            f"Q* {row[f'Qstar_cpu1@{T:g}']:.3g}" for T in HORIZONS), flush=True)
    out = dict(protocol=__doc__, horizons=HORIZONS, label_seconds_cpu1=lab, train_step_seconds=step_cache,
               classical=cand, surrogates=rows)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"experiments/inference_cost/results/break_even_{a.data}.json", "w"), indent=1, default=float)
    print("saved", f"experiments/inference_cost/results/break_even_{a.data}.json")


if __name__ == "__main__":
    main()
