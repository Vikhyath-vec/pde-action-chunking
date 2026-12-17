"""How differently do a model and the true solver respond to the same small input change? At a true frame t, the
direction is the one-step residual scaled to 1e-3 of the state norm. Reports delta = |model - solver| / |solver|,
the gain |model| / |solver| and the cosine between the two responses.

  python experiments/chunk_law/sensitivity_gap.py --dim 1
  python experiments/chunk_law/sensitivity_gap.py --dim 2 --nu 1e-5"""
import argparse, glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from data.pde1d import ETDRK4, fourier_resample

SCALE = 1e-3
cos = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=-1)
fl = lambda x: x.flatten(1).norm(dim=-1)


def stats(dm, ds):
    return dict(delta=float((fl(dm - ds) / fl(ds)).median()), gain=float((fl(dm) / fl(ds)).median()), cosine=float(cos(dm, ds).median()))


def summarize(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("delta", "gain", "cosine")}


@torch.no_grad()
def one_d():
    from eval.dynamics import load_run
    NX, NB, TE = 512, 64, 25
    full = torch.load("data/ks_memno_nu0.1.pt")["test"][:NB, :TE + 1]
    fine = fourier_resample(full.double(), NX)
    solver = ETDRK4("ks", NX, 64.0, 0.1, 0.00125)
    out = {}
    for h in (128, 64):
        for res in (32, 128):
            test, stride = full[:, :, ::256 // res], NX // res
            one, _ = load_run(sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c1_w{h}_s*"))[0], "cpu")
            print(f"\n== 1D, width {h}, {res} points", flush=True)
            for c in (1, 2, 4, 8, 16):
                per_seed = []
                for rd in sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c{c}_w{h}_s*")):
                    m, _ = load_run(rd, "cpu")
                    rows = []
                    for t in range(4, TE - c + 1, 4):
                        r = one(test[:, t - 1:t])[:, -1] - test[:, t]
                        a = SCALE * test[:, t].norm(dim=-1) / r.norm(dim=-1)
                        v = a[:, None] * r
                        ev = solver.evolve(torch.cat([fine[:, t], fine[:, t] + fourier_resample(v.double(), NX)]), 0.1 * c, 1)[:, -1, ::stride]
                        ds = (ev[NB:] - ev[:NB]).float()
                        dm = (m((test[:, t] + v)[:, None]) - m(test[:, t:t + 1]))[:, -1]
                        rows.append(stats(dm, ds))
                    per_seed.append(summarize(rows))
                s = summarize(per_seed)
                out[f"w{h}_r{res}_c{c}"] = s
                print(f"  {c:2d} frames per call: delta {s['delta']:.2f}, gain {s['gain']:.2f}, cosine {s['cosine']:.2f}", flush=True)
    json.dump(out, open("experiments/chunk_law/results/sensitivity_gap_1d.json", "w"), indent=1)


@torch.no_grad()
def two_d(nu, dev):
    from eval.utils2d import load, lift, fn
    from data.ns2d import NS2D
    NB = 8
    d = torch.load(f"data/ns_memno_nu{nu}_fine.pt")
    fine, s = d["fine"][:NB], d["meta"]
    n, sub = s["n"], round(s["dt"] / s["h"])
    saved = torch.load(f"data/ns_memno_nu{nu}.pt")["test"][:NB]
    sol = NS2D(n, nu=s["nu"], dt=s["h"], device=dev, dtype=torch.float32)

    def evolve(u0, frames):
        wh = torch.fft.rfft2(u0.to(dev)) * sol.mask
        for _ in range(frames * sub):
            wh = sol.step(wh)
        return torch.fft.irfft2(wh, s=(n, n)).cpu()

    out = {}
    for res in (64, 32):
        test, stride = saved[..., ::64 // res, ::64 // res].contiguous(), n // res
        for h in (64, 32):
            rd = lambda c: f"runs/ns_memno_nu{nu}/r{res}_ffno2d_k1_c{c}_w{h}_s0"
            one = load(rd(1))
            models = {c: (one if c == 1 else load(rd(c))) for c in (1, 2, 8)}
            rows = {c: [] for c in models}
            for t in (4, 12, 20):
                r = one(test[:, t - 1:t])[:, -1] - test[:, t]
                a = SCALE * fn(test[:, t]) / fn(r)
                v = a[:, None, None] * r
                pert = fine[:, t] + lift(v, n)
                for c, m in models.items():
                    ds = (evolve(pert, c) - fine[:, t + c])[:, ::stride, ::stride]
                    dm = (m((test[:, t] + v)[:, None]) - m(test[:, t:t + 1]))[:, -1]
                    rows[c].append(stats(dm, ds))
            print(f"\n== 2D, nu {nu}, {res} x {res}, width {h}", flush=True)
            for c in models:
                sm = summarize(rows[c])
                out[f"nu{nu}_r{res}_w{h}_c{c}"] = sm
                print(f"  {c} frames per call: delta {sm['delta']:.2f}, gain {sm['gain']:.2f}, cosine {sm['cosine']:.2f}", flush=True)
    json.dump(out, open(f"experiments/chunk_law/results/sensitivity_gap_2d_nu{nu}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--nu", default="1e-5")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    one_d() if a.dim == 1 else two_d(a.nu, a.device)
