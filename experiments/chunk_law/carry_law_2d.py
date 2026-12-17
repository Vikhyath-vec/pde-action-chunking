"""Error accounting law in 2D with a measured carry G, on the width-grid models. No training.
Needs data/ns_memno_nu<nu>_fine.pt (src/data/generate_ns2d_fine.py).

Same method as carry_law_1d.py, with landing frames sampled in pairs every 4 frames and G interpolated in between.
Scored against the measured time-averaged error relative to one-step (ns_scale/results/width_grid.json).
Also prints a noise-floor check and a linearity check.

  python experiments/chunk_law/carry_law_2d.py --nu 1e-3
  python experiments/chunk_law/carry_law_2d.py --nu 1e-5 --ladder"""
import argparse, json, sys, time
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from data.ns2d import NS2D
from eval.utils2d import load, lift, fn

T0, TE, NB, SCALE = 3, 32, 8, 1e-3
LAND = sorted({t for t in range(4, TE + 1, 4)} | {t + 1 for t in range(4, TE, 4)})



@torch.no_grad()
def down(x, stride, res):
    """Solver-grid field to the model's grid: point samples, or spectral truncation when stride is 0."""
    return x[..., ::stride, ::stride] if stride else lift(x, res)


def evolve_diff(sol, start, fine, t, sub, stride, dev, res=0):
    """start: (B, n, n) state at frame t. Returns its difference from the stored trajectory at frames t..TE on the
    model's grid, (B, TE - t + 1, res, res)."""
    n = start.shape[-1]
    wh = torch.fft.rfft2(start.to(dev)) * sol.mask
    out = [down(start - fine[:, t], stride, res)]
    for f in range(t + 1, TE + 1):
        for _ in range(sub):
            wh = sol.step(wh)
        out.append(down(torch.fft.irfft2(wh, s=(n, n)).cpu() - fine[:, f], stride, res))
    return torch.stack(out, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nu", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--ladder", action="store_true", help="the 16 x 16 and 24 x 24 (spectral) ladder models, width 64")
    a = p.parse_args()
    d = torch.load(f"data/ns_memno_nu{a.nu}_fine.pt")
    fine, s = d["fine"][:NB], d["meta"]
    n, sub = s["n"], round(s["dt"] / s["h"])
    saved = torch.load(f"data/ns_memno_nu{a.nu}.pt")["test"]
    sol = NS2D(n, nu=s["nu"], dt=s["h"], device=a.device, dtype=torch.float32)
    width_grid = json.load(open("experiments/ns_scale/results/width_grid.json"))
    out, tot, checked, t_start = {}, dict(sel=0, coh=0, inc=0, rule=0, n=0), False, time.time()
    for res in ((16, 24) if a.ladder else (64, 32)):
        spectral = 64 % res != 0
        test = lift(saved.double(), res).float().contiguous() if spectral else saved[..., ::64 // res, ::64 // res].contiguous()
        un = fn(test)                                           # (128, frames)
        stride = 0 if spectral else n // res
        for h in ((64,) if a.ladder else (64, 32)):
            key = f"nu{a.nu}_r{res}{'s' if spectral else ''}_w{h}"
            rd = lambda c: f"runs/ns_memno_nu{a.nu}/r{res}{'_fourier' if spectral else ''}_ffno2d_k1_c{c}_{'w64' if a.ladder else 'w' + str(h)}_s0"
            if a.ladder:
                mt = {c: json.load(open(rd(c) + "/metrics.json")) for c in (1, 2, 8)}
                width_grid[key] = {str(c): dict(avg=float(np.mean(m["final_err_mean"])), eps=m["eps"][-1]) for c, m in mt.items()}
            one = load(rd(1))
            with torch.no_grad():
                res1 = torch.stack([one(test[:, t - 1:t])[:, -1] - test[:, t] for t in range(T0 + 1, TE + 1)], 1)   # (128, 29, res, res)
            rho1 = torch.zeros(len(test), TE + 1); rho1[:, T0 + 1:] = fn(res1)
            C = {}
            for t in LAND:
                r = res1[:NB, t - T0 - 1]
                al = SCALE * un[:NB, t] / fn(r)
                if not checked:
                    floor = evolve_diff(sol, fine[:, t].clone(), fine, t, sub, stride, a.device, res)
                    base = evolve_diff(sol, fine[:, t] + al[:, None, None] * lift(r, n), fine, t, sub, stride, a.device, res)
                    half = evolve_diff(sol, fine[:, t] + 0.5 * al[:, None, None] * lift(r, n), fine, t, sub, stride, a.device, res)
                    print(f"checks at {key}, landing frame {t}, at the last frame: noise floor / carried perturbation "
                          f"{float((fn(floor[:, -1]) / fn(base[:, -1])).median()):.1e}; halving the perturbation changes the "
                          f"carried residual by {float((fn(2 * half[:, -1] - base[:, -1]) / fn(base[:, -1])).median()):.1e} (relative)", flush=True)
                    checked = True
                    C[t] = base / al[:, None, None, None]
                else:
                    C[t] = evolve_diff(sol, fine[:, t] + al[:, None, None] * lift(r, n), fine, t, sub, stride, a.device, res) / al[:, None, None, None]
            # G[t, n], sampled landing frames, then interpolated in t at fixed lag (log-linear)
            G = torch.full((TE + 1, TE + 1), float("nan"))
            for t in LAND:
                G[t, t:] = (fn(C[t]) / fn(C[t][:, :1])).mean(0)
            for t in range(T0 + 1, TE + 1):
                if t in LAND:
                    continue
                lo, hi = max(x for x in LAND if x < t), min(x for x in LAND if x > t)
                for lag in range(TE - t + 1):
                    glo = G[lo, lo + lag]
                    if hi + lag <= TE:
                        w = (t - lo) / (hi - lo)
                        G[t, t + lag] = torch.exp((1 - w) * torch.log(glo) + w * torch.log(G[hi, hi + lag]))
                    else:
                        G[t, t + lag] = glo
            cs = [torch.nn.functional.cosine_similarity(C[t][:, 1:].flatten(2), C[t + 1].flatten(2), dim=-1).mean()
                  for t in LAND if t + 1 in LAND and t + 1 < TE]
            cos = float(torch.stack(cs).mean()); variant = "coh" if cos >= 0.5 else "inc"

            def curve(c):
                """Law's error curve for frames 4..TE: per-call contributions (calls, 128, frames), then both sums."""
                m = one if c == 1 else load(rd(c))
                terms = []
                with torch.no_grad():
                    for st in range(T0, TE, c):
                        pr = m(test[:, st:st + 1])
                        tm = torch.zeros(len(test), TE + 1)
                        for nn_ in range(st + 1, min(st + c, TE) + 1):
                            tm[:, nn_] = fn(pr[:, nn_ - st - 1] - test[:, nn_])
                        if st + c < TE:
                            tm[:, st + c + 1:] = tm[:, st + c:st + c + 1] * G[st + c, st + c + 1:]
                        terms.append(tm)
                tm = torch.stack(terms)
                coh = (tm.sum(0) / un)[:, T0 + 1:].mean(0)
                inc = (tm.pow(2).sum(0).sqrt() / un)[:, T0 + 1:].mean(0)
                return dict(coh=coh, inc=inc)

            c1 = curve(1)
            f = width_grid[key]
            print(f"\n== nu {a.nu}, {res} x {res}, width {h}. One-step time-averaged error: measured {f['1']['avg']:.4f}; law coherent "
                  f"{float(c1['coh'].mean()):.4f}, incoherent {float(c1['inc'].mean()):.4f}")
            print(f"   mean cosine of consecutive carried residuals {cos:.2f} -> {'coherent' if variant == 'coh' else 'incoherent'} variant; "
                  f"G after 1 / 4 / 12 / 28 frames from frame 4: {G[4, 5]:.2f} / {G[4, 8]:.2f} / {G[4, 16]:.2f} / {G[4, 32]:.2f}", flush=True)
            rows = {}
            for c in (2, 8):
                cc = curve(c)
                pred = {k: float(cc[k].mean() / c1[k].mean()) for k in ("coh", "inc")}
                meas, rule = f[str(c)]["avg"] / f["1"]["avg"], f[str(c)]["eps"] / f["1"]["eps"] / c
                rows[c] = dict(measured=meas, rule=rule, coherent=pred["coh"], incoherent=pred["inc"], selected=pred[variant])
                tot["n"] += 1
                for k, v in (("sel", pred[variant]), ("coh", pred["coh"]), ("inc", pred["inc"]), ("rule", rule)):
                    tot[k] += (v < 1) == (meas < 1)
                print(f"   {c} frames: measured ratio {meas:5.2f} | law selected {pred[variant]:5.2f}  coherent {pred['coh']:5.2f}  "
                      f"incoherent {pred['inc']:5.2f} | per-frame rule {rule:5.2f}", flush=True)
            out[key] = dict(cosine=cos, variant=variant, rows=rows, one_step=dict(measured=f["1"]["avg"], coherent=float(c1["coh"].mean()),
                            incoherent=float(c1["inc"].mean())), G_from_4=[float(x) for x in G[4, 4:]])
            print(f"   ({time.time() - t_start:.0f}s)", flush=True)
    print(f"\nsign right, of {tot['n']}: law with selected variant {tot['sel']}, coherent {tot['coh']}, incoherent {tot['inc']}, per-frame rule {tot['rule']}")
    out["sign"] = tot
    name = f"experiments/chunk_law/results/carry_law_2d_nu{a.nu}{'_ladder' if a.ladder else ''}.json"
    json.dump(out, open(name, "w"), indent=1)
    print("saved " + name)


if __name__ == "__main__":
    main()
