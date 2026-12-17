"""Linear-response decomposition of rollout error at chunk boundaries (k = 1 runs):

  e_{m+1} = A_m e_m + r_m,   r_m = g_c(U_m)[-1] - U_{m+1}   (U_m = truth at frame t0 + m c)

compared with the actual rollout error for A_m = learned tangent map, exact solver tangent map, identity, and
independent injections with no propagation.

  python experiments/error_dynamics/decompose.py runs/ks22/r64_k1_c1_s0 runs/ks22/r64_k1_c8_s0"""
import argparse, json
import torch
from torch.func import jvp
import sys
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from error_dynamics.lipschitz import true_map
from models.models1d import rollout
from train.train1d import get_args, load_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--n_traj", type=int, default=32)
    p.add_argument("--no_true", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    for rd in a.run_dirs:
        model, cfg = load_run(rd, "cpu")
        assert cfg["k"] == 1
        targs = get_args([f"--{kk}={vv}" for kk, vv in cfg.items() if kk in ("data", "res", "obs", "stride")])
        _, test, meta = load_data(targs)
        test = test[: a.n_traj]
        c, t0, dt, S = cfg["c"], cfg["t0"], cfg["dt"], cfg["S"]
        M = (test.shape[1] - 1 - t0) // c
        U = test[:, t0::c][:, : M + 1]  # truth at chunk boundaries (B, M+1, S)
        with torch.no_grad():
            pred = rollout(model, test[:, t0:t0 + 1], M * c, 1, c)[:, c - 1::c]  # (B, M, S)
            r = model(U[:, :M].reshape(-1, 1, S))[:, -1].reshape(-1, M, S) - U[:, 1:]
        actual = (pred - U[:, 1:]).norm(dim=-1)
        f = lambda u: model(u)[:, -1:]
        F_true = None if a.no_true else true_map(meta, c * dt, S)
        e_l = torch.zeros_like(U[:, 0])
        e_t = torch.zeros_like(U[:, 0], dtype=torch.float64)
        out = {k: [] for k in ("lin_learned", "lin_true", "coherent", "incoherent", "actual")}
        csum, isum = torch.zeros_like(e_l), torch.zeros(U.shape[0])
        for m in range(M):
            _, Je = jvp(f, (U[:, m:m + 1],), (e_l[:, None],))
            e_l = Je[:, 0] + r[:, m]
            if F_true is not None:
                _, Jt = jvp(F_true, (U[:, m].double(),), (e_t,))
                e_t = Jt + r[:, m].double()
            csum = csum + r[:, m]
            isum = isum + r[:, m].norm(dim=-1) ** 2
            nrm = U[:, m + 1].norm(dim=-1)
            out["lin_learned"].append((e_l.norm(dim=-1) / nrm).mean().item())
            out["lin_true"].append((e_t.norm(dim=-1).float() / nrm).mean().item() if F_true else None)
            out["coherent"].append((csum.norm(dim=-1) / nrm).mean().item())
            out["incoherent"].append((isum.sqrt() / nrm).mean().item())
            out["actual"].append((actual[:, m] / nrm).mean().item())
        out["t"] = [(m + 1) * c * dt for m in range(M)]
        json.dump(out, open(f"{rd}/decompose.json", "w"))
        idx = [i for i in range(M) if out["t"][i] in {min(out["t"], key=lambda t: abs(t - T)) for T in (5, 12.5, 25)}]
        print(f"{rd} c={c}: " + " | ".join(
            f"t={out['t'][i]:g}: actual {out['actual'][i]:.4f} linL {out['lin_learned'][i]:.4f} "
            f"linT {out['lin_true'][i] if out['lin_true'][i] is None else round(out['lin_true'][i], 4)} "
            f"coh {out['coherent'][i]:.4f} incoh {out['incoherent'][i]:.4f}" for i in idx), flush=True)


if __name__ == "__main__":
    main()
