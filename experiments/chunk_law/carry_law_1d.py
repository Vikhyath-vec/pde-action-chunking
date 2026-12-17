"""Error accounting law in 1D with a measured carry G, on the width-grid models. No training.

Each one-step residual r_t is lifted to the solver grid, scaled, added to the true state and evolved by the true
solver. The result, sampled back on the model's grid, gives the carry G[t, n] = |C[t, n]| / |r_t|.

Predicted rollout error at frame n (relative to |u_n|):
  coherent:    sum over calls of eps * G        (carried residuals aligned)
  incoherent:  sqrt(sum of (eps * G)^2)         (carried residuals unrelated)
The variant is chosen by the mean cosine between consecutive carried residuals (>= 0.5 coherent). Scored against
the measured error at t = 2.5 relative to one-step (ks_scale/results/width_grid.json).

  python experiments/chunk_law/carry_law_1d.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from data.pde1d import ETDRK4, fourier_resample

torch.set_num_threads(8)
NX, T0, TE, NB = 512, 3, 25, 64          # solver grid, start frame, scored frame, test trajectories used
CS = (2, 4, 8, 16)
nrm = lambda x: x.norm(dim=-1)


@torch.no_grad()
def carry(model, test, fine, solver, stride, scale=1e-3):
    """C[t][n] (B, R) for landing frames t = T0+1..TE and n = t..TE, and the residuals r_t."""
    C, R = {}, {}
    for t in range(T0 + 1, TE + 1):
        r = (model(test[:, t - 1:t])[:, -1] - test[:, t]).double()
        a = scale * nrm(test[:, t].double()) / nrm(r)
        u0 = torch.cat([fine[:, t], fine[:, t] + a[:, None] * fourier_resample(r, NX)])
        ev = solver.evolve(u0, 0.1, TE - t)[:, :, ::stride]
        B = len(r)
        C[t] = (ev[B:] - ev[:B]) / a[:, None, None]          # (B, TE - t + 1, R); C[t][:, 0] = r
        R[t] = r
    return C, R


def main():
    full = torch.load("data/ks_memno_nu0.1.pt")["test"][:NB, :TE + 1]
    fine = fourier_resample(full.double(), NX)
    solver = ETDRK4("ks", NX, 64.0, 0.1, 0.00125)
    chk = solver.evolve(fine[:, T0], 0.1, TE - T0)[:, -1]
    print(f"solver restarted from the saved frame {T0} reproduces frame {TE} to {(nrm(chk - fine[:, TE]) / nrm(fine[:, TE])).max():.1e}")
    width_grid = json.load(open("experiments/ks_scale/results/width_grid.json"))
    out, lin_done = {}, False
    tot = dict(sel=0, coh=0, inc=0, rule=0, n=0)
    for h in (128, 64):
        for res in (32, 128):
            stride = NX // res
            test = full[:, :, ::256 // res]
            un = nrm(test.double())                           # (B, frames)
            Gs, cosines, e1 = [], [], dict(coh=[], inc=[], vec=[], meas=[])
            for rd in sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c1_w{h}_s*")):
                model, _ = load_run(rd, "cpu")
                C, R = carry(model, test, fine, solver, stride)
                if not lin_done:
                    C2, _ = carry(model, test, fine, solver, stride, scale=5e-4)
                    d = max(float((nrm(C2[t][:, -1] - C[t][:, -1]) / nrm(C[t][:, -1])).median()) for t in (T0 + 1, 15))
                    print(f"linearity: halving the perturbation changes the carried residual at frame {TE} by {d:.1e} (relative)")
                    lin_done = True
                G = torch.full((TE + 1, TE + 1, NB), float("nan"), dtype=torch.float64)
                for t in C:
                    G[t, t:] = (nrm(C[t]) / nrm(R[t])[:, None]).T
                Gs.append(G)
                at = torch.stack([C[t][:, TE - t] for t in C])                # carried residuals at the scored frame
                cosines.append(float(torch.nn.functional.cosine_similarity(at[:-1], at[1:], dim=-1).mean()))
                e1["coh"].append(float((nrm(at).sum(0) / un[:, TE]).median()))
                e1["inc"].append(float((nrm(at).pow(2).sum(0).sqrt() / un[:, TE]).median()))
                e1["vec"].append(float((nrm(at.sum(0)) / un[:, TE]).median()))
                e1["meas"].append(float(np.median(np.load(rd + "/eval.npz")["err"][:NB, TE - T0 - 1])))
            G = torch.stack(Gs).mean(0)                                        # mean over one-step seeds
            cos = float(np.mean(cosines)); variant = "coh" if cos >= 0.5 else "inc"
            one = {k: float(np.mean(v)) for k, v in e1.items()}
            f = width_grid[f"w{h}_r{res}"]
            M = lambda c, k: float(np.mean([r[k] for r in f[str(c)]]))
            print(f"\n== width {h}, {res} points. One-step: measured error at t=2.5 {one['meas']:.4g}; law coherent "
                  f"{one['coh']:.4g}, incoherent {one['inc']:.4g}, exact linear carry {one['vec']:.4g}")
            print(f"   mean cosine of consecutive carried residuals {cos:.2f} -> {'coherent' if variant == 'coh' else 'incoherent'} variant; "
                  f"G from frame 4 to 25: {float(G[T0 + 1, TE].mean()):.2f}, from 15: {float(G[15, TE].mean()):.2f}, from 24: {float(G[24, TE].mean()):.2f}")
            rows = {}
            for c in CS:
                pc = dict(coh=[], inc=[])
                for rd in sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c{c}_w{h}_s*")):
                    model, _ = load_run(rd, "cpu")
                    terms = []                                                 # per-call contributions at frame TE, each (B,)
                    with torch.no_grad():
                        s = T0
                        while s < TE:
                            p = model(test[:, s:s + 1]).double()
                            if s + c <= TE:
                                terms.append(nrm(p[:, -1] - test[:, s + c]) * G[s + c, TE])
                            else:
                                terms.append(nrm(p[:, TE - s - 1] - test[:, TE]))
                            s += c
                    tm = torch.stack(terms)
                    pc["coh"].append(float((tm.sum(0) / un[:, TE]).median()))
                    pc["inc"].append(float((tm.pow(2).sum(0).sqrt() / un[:, TE]).median()))
                pred = {k: float(np.mean(v)) / one[k] for k, v in pc.items()}
                meas, rule = M(c, "end") / M(1, "end"), M(c, "eps") / M(1, "eps") / c
                rows[c] = dict(measured=meas, rule=rule, coherent=pred["coh"], incoherent=pred["inc"], selected=pred[variant])
                tot["n"] += 1
                for k, v in (("sel", pred[variant]), ("coh", pred["coh"]), ("inc", pred["inc"]), ("rule", rule)):
                    tot[k] += (v < 1) == (meas < 1)
                print(f"   {c:2d} frames: measured ratio {meas:6.2f} | law selected {pred[variant]:6.2f}  coherent {pred['coh']:6.2f}  "
                      f"incoherent {pred['inc']:6.2f} | per-frame rule {rule:5.2f}")
            out[f"w{h}_r{res}"] = dict(cosine=cos, variant=variant, one_step=one, rows=rows,
                                       G_to_end=[float(G[t, TE].mean()) for t in range(T0 + 1, TE + 1)])
    print(f"\nsign right, of {tot['n']}: law with selected variant {tot['sel']}, coherent {tot['coh']}, incoherent {tot['inc']}, per-frame rule {tot['rule']}")
    out["sign"] = tot
    json.dump(out, open("experiments/chunk_law/results/carry_law_1d.json", "w"), indent=1)
    print("saved experiments/chunk_law/results/carry_law_1d.json")


if __name__ == "__main__":
    main()
