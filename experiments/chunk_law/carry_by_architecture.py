"""How far a one-step model's residual travels to the scored frame (carry G) and how aligned consecutive carried
residuals are, measured the same way for the FFNO and the U-Net.

Each residual r_t is lifted to the solver grid, scaled to 1e-3 of the state norm, added to the true state and evolved
by the true solver. The difference from the unperturbed evolution, sampled back on the model's grid, is the carried
residual C[t, n]. G[t, n] = |C[t, n]| / |r_t|.

  python experiments/chunk_law/carry_by_architecture.py --arch ffno
  python experiments/chunk_law/carry_by_architecture.py --arch unet"""
import argparse, glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from data.pde1d import ETDRK4, fourier_resample

DATA, SAVED, NX = "ks_memno_nu0.1_s384", 384, 768  # dataset, saved grid, solver grid
T0, TE, NB = 3, 25, 64  # start frame, scored frame, test trajectories
GRIDS = (48, 96)
nrm = lambda x: x.norm(dim=-1)
torch.set_num_threads(8)


@torch.no_grad()
def carry(model, test, fine, solver, stride, scale=1e-3):
    """C[t][n] (B, R) for landing frames t = T0+1..TE and n = t..TE, plus the residuals r_t."""
    C, R = {}, {}
    for t in range(T0 + 1, TE + 1):
        r = (model(test[:, t - 1:t])[:, -1] - test[:, t]).double()
        a = scale * nrm(test[:, t].double()) / nrm(r)
        u0 = torch.cat([fine[:, t], fine[:, t] + a[:, None] * fourier_resample(r, NX)])
        ev = solver.evolve(u0, 0.1, TE - t)[:, :, ::stride]
        B = len(r)
        C[t] = (ev[B:] - ev[:B]) / a[:, None, None]
        R[t] = r
    return C, R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=("ffno", "unet"))
    a = p.parse_args()
    pat = (lambda res: f"runs/{DATA}/r{res}_k1_c1_w128_s*") if a.arch == "ffno" else \
          (lambda res: f"runs/{DATA}/r{res}_unet_k1_c1_unet_s*")

    full = torch.load(f"data/{DATA}.pt")["test"][:NB, :TE + 1]
    fine = fourier_resample(full.double(), NX)
    solver = ETDRK4("ks", NX, 64.0, 0.1, 0.00125)
    chk = solver.evolve(fine[:, T0], 0.1, TE - T0)[:, -1]
    print(f"solver restarted from saved frame {T0} reproduces frame {TE} to "
          f"{(nrm(chk - fine[:, TE]) / nrm(fine[:, TE])).max():.1e}", flush=True)

    out, lin_done = {}, False
    for res in GRIDS:
        stride, test = NX // res, full[:, :, ::SAVED // res].contiguous()
        un = nrm(test.double())
        rds = sorted(glob.glob(pat(res)))
        if not rds:
            print(f"  res {res}: no {a.arch} one-step runs on disk, skipped", flush=True)
            continue
        Gs, cosines, one = [], [], dict(coh=[], inc=[], vec=[], meas=[])
        for rd in rds:
            model, _ = load_run(rd, "cpu")
            C, R = carry(model, test, fine, solver, stride)
            if not lin_done:
                C2, _ = carry(model, test, fine, solver, stride, scale=5e-4)
                d = max(float((nrm(C2[t][:, -1] - C[t][:, -1]) / nrm(C[t][:, -1])).median()) for t in (T0 + 1, 15))
                print(f"linearity: halving the perturbation moves the carried residual at frame {TE} by {d:.1e}", flush=True)
                lin_done = True
            G = torch.full((TE + 1, TE + 1, NB), float("nan"), dtype=torch.float64)
            for t in C:
                G[t, t:] = (nrm(C[t]) / nrm(R[t])[:, None]).T
            Gs.append(G)
            at = torch.stack([C[t][:, TE - t] for t in C])
            cosines.append(float(torch.nn.functional.cosine_similarity(at[:-1], at[1:], dim=-1).mean()))
            one["coh"].append(float((nrm(at).sum(0) / un[:, TE]).median()))
            one["inc"].append(float((nrm(at).pow(2).sum(0).sqrt() / un[:, TE]).median()))
            one["vec"].append(float((nrm(at.sum(0)) / un[:, TE]).median()))
            one["meas"].append(float(np.median(np.load(rd + "/eval.npz")["err"][:NB, TE - T0 - 1])))
        G = torch.stack(Gs).mean(0)
        cos = float(np.mean(cosines))
        o = {k: float(np.mean(v)) for k, v in one.items()}
        g = [float(G[t, TE].mean()) for t in range(T0 + 1, TE + 1)]
        out[res] = dict(arch=a.arch, seeds=len(rds), cosine=cos, variant="coh" if cos >= 0.5 else "inc",
                        one_step=o, G_to_end=g, G_from_4=g[0], G_from_15=float(G[15, TE].mean()),
                        G_from_24=float(G[24, TE].mean()), G_mean=float(np.mean(g)))
        print(f"\n== {a.arch}, {res} points, {len(rds)} seeds. One-step measured error at t=2.5 {o['meas']:.4g}; "
              f"law coherent {o['coh']:.4g}, incoherent {o['inc']:.4g}, exact linear carry {o['vec']:.4g}")
        print(f"   alignment, mean cosine of consecutive carried residuals {cos:.3f} -> "
              f"{'coherent' if cos >= 0.5 else 'incoherent'} variant")
        print(f"   carry to frame {TE}: from frame 4 {g[0]:.3f}, from 15 {float(G[15, TE].mean()):.3f}, "
              f"from 24 {float(G[24, TE].mean()):.3f}, mean over landing frames {np.mean(g):.3f}", flush=True)
    json.dump(out, open(f"experiments/chunk_law/results/carry_{a.arch}.json", "w"), indent=1)
    print(f"\nsaved results/i2_carry_{a.arch}.json")


if __name__ == "__main__":
    main()
