"""Does the true PDE amplify the directions in which a trained one-step model makes its errors? Pushes each
teacher-forced residual through the exact linearized solver for 1 to 16 frames and reports its growth, next to
random directions.

  python experiments/error_dynamics/error_growth.py runs/ks22/r64_k1_c1_s0 [...]"""
import argparse, json, os
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from error_dynamics.contraction import tangent_step
from eval.dynamics import load_run
from data.pde1d import ETDRK4, fourier_resample

S_FRAMES = (1, 2, 4, 8, 16)


def propagate(meta, base, W, frames):
    """base: (B, nx) state on the solver grid; W: (B, m, nx) tangents. Returns {s: (B, m, nx)} after s frames."""
    solver = ETDRK4(meta["pde"], meta["nx"], meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
    v, Wh = torch.fft.rfft(base), torch.fft.rfft(W)
    per = round(meta["dt"] * meta.get("stride", 1) / meta["h"])
    out, step = {}, 0
    for s in frames:
        while step < s * per:
            v, Wh = tangent_step(solver, v, Wh)
            step += 1
        out[s] = torch.fft.irfft(Wh, n=meta["nx"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--n_traj", type=int, default=16)
    p.add_argument("--n_random", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--frames", default="1,2,4,8,16", help="propagation lengths s (frames); those that do not fit are dropped")
    p.add_argument("--out", default="experiments/error_dynamics/results/error_growth.json")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    res_path = a.out
    allres = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for rd in a.run_dirs:
        model, cfg = load_run(rd, "cpu")
        d = torch.load(f"data/{cfg['data']}.pt")
        meta, full = d["meta"], d["test"][: a.n_traj].double()  # full-resolution stored trajectories
        st = cfg.get("stride", 1)  # a model trained on every st-th frame: frames and propagation in its units
        full, meta = full[:, ::st], dict(meta, stride=st)
        Sm, Sf, nx = cfg["S"], full.shape[-1], meta["nx"]
        coarse = full[..., :: Sf // Sm]  # what the model sees
        c = cfg["c"]
        frames = [s for s in map(int, a.frames.split(",")) if cfg["t0"] + c + s < full.shape[1]]
        times = list(range(cfg["t0"], full.shape[1] - c - max(frames), 25))
        X = torch.cat([coarse[:, t:t + 1] for t in times]).float()
        Y = torch.cat([coarse[:, t + c] for t in times])
        base = fourier_resample(torch.cat([full[:, t + c] for t in times]), nx)
        with torch.no_grad():
            r = model(X)[:, -1].double() - Y
        r = r - r.mean(-1, keepdim=True)
        g = torch.Generator().manual_seed(0)
        R = torch.randn(len(r), a.n_random, Sm, dtype=torch.float64, generator=g)
        R = R - R.mean(-1, keepdim=True)
        W = fourier_resample(torch.cat([r[:, None], R], 1), nx)
        out = propagate(meta, base, W, frames)
        norm0 = torch.cat([r[:, None], R], 1).norm(dim=-1)
        row = dict(data=cfg["data"], c=c, res=Sm, growth_residual={}, growth_random={})
        for s, Ws in out.items():
            G = fourier_resample(Ws, Sm).norm(dim=-1) / norm0
            row["growth_residual"][s] = float(G[:, 0].median())
            row["growth_random"][s] = float(G[:, 1:].median())
        allres[rd.rstrip("/")] = row
        print(f"{rd}: growth of the model's error vs random directions over s frames: " +
              "  ".join(f"s={s}: {row['growth_residual'][s]:.3f} / {row['growth_random'][s]:.3f}" for s in frames), flush=True)
        json.dump(allres, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()
