"""Along each model's own rollout, compare how the inherited error is carried forward by the learned chunk map and by
the true PDE, and the new error each call adds. Medians over trajectories and calls.

  python experiments/error_dynamics/propagation.py runs/kdvb_nu0.03/r64_k1_c1_s0 [...]"""
import argparse, json, os
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import rollout
from data.pde1d import ETDRK4, fourier_resample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--n_traj", type=int, default=32)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", default="experiments/error_dynamics/results/propagation.json")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    allres = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for rd in a.run_dirs:
        model, cfg = load_run(rd, "cpu")
        assert cfg["k"] == 1 and cfg.get("stride", 1) == 1
        d = torch.load(f"data/{cfg['data']}.pt")
        meta, full = d["meta"], d["test"][: a.n_traj].float()
        Sm, Sf, c, t0 = cfg["S"], full.shape[-1], cfg["c"], cfg["t0"]
        u = full[..., :: Sf // Sm]
        F = u.shape[1]
        solver = ETDRK4(meta["pde"], meta["nx"], meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
        with torch.no_grad():
            pred = rollout(model, u[:, t0:t0 + 1], F - 1 - t0, 1, c)  # frames t0+1 .. F-1
            rows = []
            for t in range(t0 + c, F - c, c):
                uh, ut = pred[:, t - t0 - 1], u[:, t]
                e_in = uh - ut
                g = model(torch.stack([uh, ut])[:, :, None].flatten(0, 1))[:, -1].view(2, -1, Sm)
                S = solver.evolve(fourier_resample(torch.cat([uh, ut]).double(), meta["nx"]), meta["dt"], c)[:, -1]
                S = fourier_resample(S, Sm).float().view(2, -1, Sm)
                L, T, ell = g[0] - g[1], S[0] - S[1], g[1] - S[1]
                n = ut.norm(dim=-1)
                rows.append(dict(t=t, e_in=(e_in.norm(dim=-1) / n), A_l=L.norm(dim=-1) / e_in.norm(dim=-1),
                                 A_t=T.norm(dim=-1) / e_in.norm(dim=-1),
                                 cos=(L * T).sum(-1) / (L.norm(dim=-1) * T.norm(dim=-1)),
                                 ell=ell.norm(dim=-1) / n))
        cat = {k: torch.stack([r[k] for r in rows]).numpy() for k in ("e_in", "A_l", "A_t", "cos", "ell")}
        ok = np.isfinite(cat["A_l"]) & (cat["e_in"] < 0.5)
        res = dict(data=cfg["data"], c=c, dt=meta["dt"], A_learned=float(np.median(cat["A_l"][ok])),
                   A_true=float(np.median(cat["A_t"][ok])), ratio=float(np.median((cat["A_l"] / cat["A_t"])[ok])),
                   cos=float(np.median(cat["cos"][ok])), new_error=float(np.median(cat["ell"][ok])),
                   by_time={int(r["t"]): dict(A_l=float(np.median(r["A_l"])), A_t=float(np.median(r["A_t"])))
                            for r in rows})
        allres[rd.rstrip("/")] = res
        print(f"{rd}: inherited error amplified per call by learned map {res['A_learned']:.3f}, by true PDE "
              f"{res['A_true']:.3f} (learned/true {res['ratio']:.2f}, alignment {res['cos']:.2f}); new error per call "
              f"{res['new_error']:.4f}", flush=True)
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
