"""Tangent dynamics of learned chunk maps vs the true solver.

  ftle_learned  leading finite-time Lyapunov exponent of the learned map, along the truth or the model's rollout
  lip_learned   local Lipschitz constant of one call, by power iteration
  ftle_true     the same for the exact solver on stored trajectories

  python src/eval/dynamics.py runs/ks_nu0.1/r128_k1_c4_s0"""
import argparse
import json
import sys
import numpy as np
import torch
from torch.func import jvp, vjp
sys.path[:0] = ["src", "experiments"]
from models.models1d import build_model
from data.pde1d import ETDRK4, fourier_resample
from train.train1d import load_data


def load_run(run_dir, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    cfg = json.load(open(f"{run_dir}/config.json"))
    model = build_model(cfg.get("arch", "ffno"), k=cfg["k"], c=cfg["c"], S=cfg["S"], h=cfg["h"], modes=cfg["modes"], n_layers=cfg["n_layers"],
                   scale=cfg["scale"], residual=cfg["residual"], spectral_norm=cfg.get("spectral_norm", False))
    model.load_state_dict(torch.load(f"{run_dir}/model.pt", map_location="cpu"))
    model.requires_grad_(False)
    return model.to(device).eval(), cfg


def window_map(model, k):
    return lambda W: torch.cat([W, model(W)], dim=1)[:, -k:]


def ftle_learned(model, test, k, c, t0, n_calls, along="truth", seed=0):
    """Returns per-call log growth (n_calls, B) of a tangent vector under the learned window map."""
    f = window_map(model, k)
    B, F, S = test.shape
    g = torch.Generator(device=test.device).manual_seed(seed)
    v = torch.randn(B, k, S, device=test.device, generator=g)
    v = v / v.flatten(1).norm(dim=1)[:, None, None]
    W = test[:, t0 - k + 1:t0 + 1]
    logs = []
    for m in range(n_calls):
        t = t0 + m * c
        if along == "truth":
            W = test[:, t - k + 1:t + 1]
        Wn, Jv = jvp(f, (W,), (v,))
        nrm = Jv.flatten(1).norm(dim=1)
        logs.append(torch.log(nrm))
        v = Jv / nrm[:, None, None]
        W = Wn.detach()
    return torch.stack(logs).cpu().numpy()


def lip_learned(model, test, k, ts, n_iter=30, seed=0):
    """sigma_max of J_g (window -> full c-chunk) at ground-truth windows ending at frames ts. Returns (len(ts), B)."""
    out = []
    g = torch.Generator(device=test.device).manual_seed(seed)
    for t in ts:
        W = test[:, t - k + 1:t + 1]
        _, pullback = vjp(model, W)
        v = torch.randn(W.shape, device=W.device, generator=g)
        for _ in range(n_iter):
            v = v / v.flatten(1).norm(dim=1)[:, None, None]
            _, Jv = jvp(model, (W,), (v,))
            (v,) = pullback(Jv)
        out.append(v.flatten(1).norm(dim=1).sqrt())  # ||J^T J v|| -> sigma^2
    return torch.stack(out).cpu().numpy()


def ftle_true(u_frames, pde, Lx, nu, dt, nx_solve=512, h=0.00125, n_frames=None, seed=0, beta=0.0):
    """Leading FTLE of the exact solver along stored trajectories, per frame interval dt.
    u_frames: (B, F, S) float tensor (CPU). Tangent propagated through ETDRK4 from each stored frame
    (re-anchored on the stored trajectory each interval). Returns per-interval log growth (F-1, B)."""
    solver = ETDRK4(pde, nx_solve, Lx, nu, h, beta=beta)
    sub = round(dt / h)
    B, F, S = u_frames.shape
    n_frames = n_frames or F

    def flow(v_hat):
        for _ in range(sub):
            v_hat = solver.step(v_hat)
        return v_hat

    g = torch.Generator().manual_seed(seed)
    w = fourier_resample(torch.randn(B, S, generator=g, dtype=torch.float64), nx_solve)
    w = w / w.norm(dim=1, keepdim=True)
    logs = []
    for t in range(n_frames - 1):
        u = fourier_resample(u_frames[:, t].double(), nx_solve)
        _, Jw_hat = jvp(flow, (torch.fft.rfft(u),), (torch.fft.rfft(w),))
        Jw = torch.fft.irfft(Jw_hat, n=nx_solve)
        nrm = Jw.norm(dim=1)
        logs.append(torch.log(nrm))
        w = Jw / nrm[:, None]
    return torch.stack(logs).numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--n_traj", type=int, default=64)
    p.add_argument("--lip_every", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    model, cfg = load_run(a.run_dir, a.device)
    sys.argv = [sys.argv[0]] + [f"--{kk}={vv}" for kk, vv in cfg.items() if kk in ("data", "res", "obs", "stride")]
    from train.train1d import get_args
    targs = get_args(sys.argv[1:])
    _, test, meta = load_data(targs)
    test = test[: a.n_traj].to(a.device)
    k, c, t0, dt = cfg["k"], cfg["c"], cfg["t0"], cfg["dt"]
    n_calls = (test.shape[1] - 1 - t0) // c
    res = {}
    for along in ("truth", "rollout"):
        lg = ftle_learned(model, test, k, c, t0, n_calls, along)
        res[f"ftle_{along}_percall"] = lg.mean(1).tolist()
        burn = max(1, n_calls // 5)
        res[f"ftle_{along}"] = float(lg[burn:].mean() / (c * dt))
    ts = list(range(max(k - 1, t0), test.shape[1] - c, a.lip_every))
    lip = lip_learned(model, test, k, ts)
    res["lip_ts"] = ts
    res["lip_mean"] = lip.mean(1).tolist()
    json.dump(res, open(f"{a.run_dir}/dynamics.json", "w"))
    print(f"{a.run_dir}: FTLE truth {res['ftle_truth']:.3f}  rollout {res['ftle_rollout']:.3f}  "
          f"mean log Lip/call {np.log(lip).mean():.3f}")
