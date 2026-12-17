"""How contractive is a PDE's flow on its own data? Two measurements on mean-zero perturbations:

  1. instantaneous rate  mu_inf(u) = -lambda_max(P Sym(DF(u)) P), the logarithmic norm of the linearized generator
  2. finite-time factor  kappa(tau, u) = sigma_max(P DS_tau(u) P) of the exact solver over a chunk of duration
     tau = c dt, from the linearized ETDRK4 step. kappa < 1 means the true chunk map shrinks every perturbation.

  python experiments/error_dynamics/contraction.py heat_nu0.02 ks22 kdvb_nu0"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from data.pde1d import ETDRK4, fourier_resample

TAU_FRAMES = (1, 2, 4, 8, 16, 32)


def re_symbol(meta, k, Lx):
    q = 2 * np.pi / Lx * k
    nu = meta["nu"]
    if meta["pde"] == "ks":
        return q ** 2 - nu * q ** 4
    return -nu * q ** 2  # heat, burgers, kdvb (the dispersive i beta q^3 part is skew-adjoint)


def mu_inf(u, meta):
    """u: (n,) float64 state on a uniform periodic grid. Returns -lambda_max of P Sym(DF(u)) P on mean-zero
    functions (positive = every perturbation shrinks at this instant)."""
    n, Lx = len(u), meta["Lx"]
    k = np.fft.fftfreq(n, d=1.0 / n)
    m = re_symbol(meta, np.abs(k), Lx)
    C = np.real(np.fft.ifft(m[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0))
    C = 0.5 * (C + C.T)
    if meta["pde"] != "heat":
        ux = np.real(np.fft.ifft(1j * 2 * np.pi / Lx * k * np.fft.fft(u)))
        C = C - 0.5 * np.diag(ux)
    Q = np.linalg.qr(np.eye(n)[:, 1:] - 1.0 / n)[0]  # orthonormal basis of mean-zero vectors
    return -np.linalg.eigvalsh(Q.T @ C @ Q).max()


def tangent_step(solver, v, W):
    """Exact linearization of one ETDRK4 step at spectral state v (B, nf) applied to tangents W (B, m, nf)."""
    nx = solver.nx

    def N(x):
        if solver.pde == "heat":
            return torch.zeros_like(x)
        u = torch.fft.irfft(x, n=nx)
        return solver.g * torch.fft.rfft(u * u)

    def DN(x, y):  # derivative of N at x in direction y (y has an extra tangent axis)
        if solver.pde == "heat":
            return torch.zeros_like(y)
        u = torch.fft.irfft(x, n=nx)[:, None]
        return solver.g * torch.fft.rfft(2 * u * torch.fft.irfft(y, n=nx))

    E, E2, Q, f1, f2, f3 = solver.E, solver.E2, solver.Q, solver.f1, solver.f2, solver.f3
    Nv = N(v); a = E2 * v + Q * Nv; Na = N(a); b = E2 * v + Q * Na; Nb = N(b)
    c = E2 * a + Q * (2 * Nb - Nv); Nc = N(c)
    dNv = DN(v, W); da = E2 * W + Q * dNv; dNa = DN(a, da); db = E2 * W + Q * dNa; dNb = DN(b, db)
    dc = E2 * da + Q * (2 * dNb - dNv); dNc = DN(c, dc)
    v_new = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
    W_new = E * W + dNv * f1 + 2 * (dNa + dNb) * f2 + dNc * f3
    return v_new, W_new


def singular_values(U, meta, taus):
    """U: (B, S) float64 states on the stored grid. For each tau (in frames) returns the singular values (B, S-1) of
    the exact tau-map's Jacobian restricted to mean-zero perturbations on the stored grid (solved on the dataset's
    solver grid), by propagating a full orthonormal mean-zero basis forward through the linearized solver."""
    B, S = U.shape
    nx = meta["nx"]
    solver = ETDRK4(meta["pde"], nx, meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
    Qb = torch.linalg.qr(torch.eye(S, dtype=torch.float64)[:, 1:] - 1.0 / S)[0]  # (S, S-1) mean-zero basis
    W = torch.fft.rfft(fourier_resample(Qb.T.contiguous(), nx))[None].expand(B, -1, -1).clone()  # (B, S-1, nf)
    v = torch.fft.rfft(fourier_resample(U, nx))
    per_frame = round(meta["dt"] / meta["h"])
    out, step = {}, 0
    for c in sorted(taus):
        while step < c * per_frame:
            v, W = tangent_step(solver, v, W)
            step += 1
        J = fourier_resample(torch.fft.irfft(W, n=nx), S) @ Qb  # (B, S-1 inputs, S-1 outputs) in the basis
        out[c] = torch.linalg.svdvals(J).numpy()
    return out


def summ(x):
    x = np.asarray(x)
    return dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)),
                min=float(x.min()), max=float(x.max()), frac_pos=float((x > 0).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+")
    p.add_argument("--n_traj", type=int, default=16)
    p.add_argument("--n_times", type=int, default=4)
    p.add_argument("--n_states_sv", type=int, default=0, help="limit states for the Jacobian SVD (0 = all)")
    p.add_argument("--max_n", type=int, default=512, help="grid for the instantaneous eigenproblem")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs("experiments/error_dynamics/results/contraction", exist_ok=True)
    for name in a.datasets:
        t0 = time.time()
        d = torch.load(f"data/{name}.pt")
        meta, test = d["meta"], d["test"].double()
        F_ = test.shape[1]
        last = F_ - 1 - max(TAU_FRAMES)
        times = np.linspace(3, max(last, 3), a.n_times).round().astype(int)
        U = torch.cat([test[: a.n_traj, t] for t in times])  # (n_traj * n_times, S)
        n_eig = min(meta["nx"], a.max_n)
        U_eig = fourier_resample(U, n_eig) if n_eig != U.shape[-1] else U
        mi = [mu_inf(u.numpy(), meta) for u in U_eig]
        out = dict(data=name, pde=meta["pde"], nu=meta["nu"], beta=meta.get("beta", 0.0), Lx=meta["Lx"], dt=meta["dt"],
                   n_states=len(U), times=times.tolist(), eig_grid=n_eig, mu_inf=summ(mi), tau_frames=list(TAU_FRAMES),
                   log_kappa={}, rate={})
        print(f"{name}: mu_inf median {np.median(mi):+.4f}  min {np.min(mi):+.4f}  "
              f"frac contracting {np.mean(np.array(mi) > 0):.2f}", flush=True)
        sv = singular_values(U[: a.n_states_sv] if a.n_states_sv else U, meta, TAU_FRAMES)
        out["n_expanding"] = {}
        for c in TAU_FRAMES:
            lk = np.log(sv[c][:, 0])
            out["log_kappa"][str(c)] = summ(lk)
            out["rate"][str(c)] = summ(-lk / (c * meta["dt"]))
            out["n_expanding"][str(c)] = summ((sv[c] > 1).sum(1))
            out.setdefault("log_sv_median", {})[str(c)] = np.median(np.log(sv[c]), axis=0).tolist()
            out.setdefault("n_dirs", sv[c].shape[1])
            print(f"  tau = {c:2d} frames ({c * meta['dt']:.2f}): log kappa median {np.median(lk):+.4f} "
                  f"[p10 {np.percentile(lk, 10):+.4f}, max {lk.max():+.4f}]  frac kappa<1 {np.mean(lk < 0):.2f}  "
                  f"expanding directions median {np.median((sv[c] > 1).sum(1)):.0f}", flush=True)
        out["seconds"] = time.time() - t0
        json.dump(out, open(f"experiments/error_dynamics/results/contraction/{name}.json", "w"), indent=1)
        print(f"  saved results/contraction/{name}.json ({out['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
