"""Per-call local Lipschitz constants of the learned map and of the exact solver over the same time c dt, by power
iteration at true states. Reports the mean log ratio between the two.

  python experiments/error_dynamics/lipschitz.py runs/ks22/r64_k1_c1_s0 --device cpu"""
import argparse, json, sys
import numpy as np
import torch
from torch.func import jvp, vjp
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from data.pde1d import ETDRK4, fourier_resample
from train.train1d import get_args, load_data


def sigma_max(f, x, n_iter=30, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    v = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=g)
    _, pullback = vjp(f, x)
    for _ in range(n_iter):
        v = v / v.flatten(1).norm(dim=1).view(-1, *[1] * (v.dim() - 1))
        _, Jv = jvp(f, (x,), (v,))
        (v,) = pullback(Jv)
    return v.flatten(1).norm(dim=1).sqrt()


def true_map(meta, tau, S, nx_solve=None):
    nx_solve = nx_solve or meta["nx"]
    solver = ETDRK4(meta["pde"], nx_solve, meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
    sub = round(tau / meta["h"])

    def F(u):  # (B, S) float64
        v = torch.fft.rfft(fourier_resample(u, nx_solve))
        for _ in range(sub):
            v = solver.step(v)
        return fourier_resample(torch.fft.irfft(v, n=nx_solve), S)
    return F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--n_traj", type=int, default=32)
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no_true", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    for rd in a.run_dirs:
        model, cfg = load_run(rd, a.device)
        if cfg["k"] != 1:
            print(f"{rd}: skip (k>1)")
            continue
        targs = get_args([f"--{kk}={vv}" for kk, vv in cfg.items() if kk in ("data", "res", "obs", "stride")])
        _, test, meta = load_data(targs)
        test = test[: a.n_traj]
        c, dt, S = cfg["c"], cfg["dt"], cfg["S"]
        ts = list(range(cfg["t0"], test.shape[1] - c, a.every))
        f_learn = lambda W: model(W)[:, -1:]
        F_true = true_map(meta, c * dt, S)
        ll, lt = [], []
        for t in ts:
            u = test[:, t:t + 1].to(a.device)
            ll.append(torch.log(sigma_max(f_learn, u)).cpu().numpy())
            if not a.no_true:
                lt.append(torch.log(sigma_max(F_true, test[:, t].double())).numpy())
        ll = np.array(ll)
        out = dict(ts=ts, log_lip_learned=ll.mean(1).tolist(), log_lip_learned_mean=float(ll.mean()))
        msg = f"{rd}: c={c} log Lip learned {ll.mean():.4f}"
        if lt:
            lt = np.array(lt)
            out.update(log_lip_true=lt.mean(1).tolist(), log_lip_true_mean=float(lt.mean()),
                       delta_lip=float((ll - lt).mean()), delta_lip_std=float((ll - lt).std()))
            msg += f"  true {lt.mean():.4f}  delta_c {out['delta_lip']:+.4f} (±{out['delta_lip_std']:.3f})"
        json.dump(out, open(f"{rd}/lipschitz.json", "w"))
        print(msg, flush=True)


if __name__ == "__main__":
    main()
