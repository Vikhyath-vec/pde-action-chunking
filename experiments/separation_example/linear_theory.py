"""A contractive linear PDE observed through its coarsest mode, where the best one-step surrogate diverges and
chunked surrogates whose chunk outlasts the transient are stable.

PDE: u_t = nu u_xx + 2B cos(x) u on (0, pi), u = 0 at both ends. In the basis sin(nx):
    da_n/dt = -nu n^2 a_n + B (a_{n-1} + a_{n+1}),   a_0 = 0.
Observed: x = a_1. Initial data: u_0 = z (sin x + k sin 2x). The best surrogate predicting r frames ahead is
x -> h(r dt) x with h(t) = a_1(t) / a_1(0).

  python experiments/separation_example/linear_theory.py"""
import json
import numpy as np
from scipy.linalg import eigh, expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style

NU, B, K, NM, DT = 1.0, 1.5, 1.0, 48, 0.05
MU_BOUND = min(NU - B / 2, 4 * NU - 5 * B / 2)          # quadratic-form bound with weights 1/2
CS = (1, 2, 4, 8, 16, 32)
N_FRAMES = 400

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5})


def operator(nu=NU, b=B, nm=NM):
    n = np.arange(1, nm + 1)
    return np.diag(-nu * n ** 2.0) + b * (np.eye(nm, k=1) + np.eye(nm, k=-1))


def profile(k=K, nm=NM):
    p = np.zeros(nm); p[0] = 1.0; p[1] = k
    return p


def h_fn(L, p):
    w, V = eigh(L)
    coef = V.T @ p
    return lambda t: (V[0] * np.exp(w * np.asarray(t, float)[..., None])) @ coef, w


def fd_check(nu=NU, b=B, k=K, ng=400):
    """Same quantity from a finite-difference discretization in physical space (independent of the mode coupling)."""
    x = np.linspace(0, np.pi, ng + 2)[1:-1]; dx = x[1] - x[0]
    D2 = (np.eye(ng, k=1) - 2 * np.eye(ng) + np.eye(ng, k=-1)) / dx ** 2
    A = nu * D2 + np.diag(2 * b * np.cos(x))
    u0 = np.sin(x) + k * np.sin(2 * x)
    return {t: float((2 / np.pi) * np.sum((expm(t * A) @ u0) * np.sin(x)) * dx) for t in (0.1, 0.5, 1.0, 2.0)}


def rollout(h, c, n=N_FRAMES):
    """Observed amplitude of the chunked rollout of the exact (Bayes) surrogate, x0 = 1."""
    out, x = [], 1.0
    while len(out) < n:
        out += [h(r * DT) * x for r in range(1, c + 1)]
        x = out[-1]
    return np.array(out[:n])


def pooled_gain(h, T_rec, c=1):
    """Least-squares gain of a c-frame surrogate trained on all windows of records of duration T_rec (fixed profile)."""
    L = int(round(T_rec / DT))
    t = np.arange(0, L - c + 1) * DT
    if len(t) == 0:
        return np.nan
    return float(np.sum(h(t) * h(t + c * DT)) / np.sum(h(t) ** 2))


def main():
    L = operator()
    h, w = h_fn(L, profile())
    ts = np.linspace(0, 6, 6001)
    hs = h(ts)
    t_ret = float(ts[np.where((hs <= 1) & (ts > 1e-3))[0][0]])
    t0_bound = float(np.log(1 + K * K) / (2 * MU_BOUND))
    gains = {c: float(h(c * DT)) for c in CS}
    c_star = next(c for c in range(1, 10000) if abs(h(c * DT)) < 1)
    truth = h(np.arange(1, N_FRAMES + 1) * DT)
    rolls = {c: rollout(h, c) for c in CS}
    err = {c: np.abs(rolls[c] - truth) for c in CS}
    recs = np.round(np.arange(0.1, 3.01, 0.05), 3)
    res = dict(nu=NU, B=B, k=K, dt=DT, lambda_max=float(w[-1]), mu_bound=MU_BOUND, h_prime_0=B * K - NU,
               h_peak=float(hs.max()), t_peak=float(ts[hs.argmax()]), t_return=t_ret, t0_bound=t0_bound,
               c_star=c_star, gain=gains, err_final={c: float(err[c][-1]) for c in CS},
               err_max={c: float(err[c].max()) for c in CS}, truth_final=float(truth[-1]),
               fd_check=fd_check(), galerkin_check={t: float(h(t)) for t in (0.1, 0.5, 1.0, 2.0)},
               pooled_one_step={float(T): pooled_gain(h, T) for T in recs},
               tolerance_one_step=float(h(DT) - 1), tolerance_chunk16=float(1 - abs(h(16 * DT))))
    json.dump(res, open("experiments/separation_example/results/linear_theory.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("pooled_one_step",)}, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4))
    a = ax[0]
    a.plot(ts, hs, color=INK, lw=1.6)
    a.axhline(1, color=INK2, lw=0.8, ls=":")
    a.axvline(t_ret, color=CAT[1], lw=1, ls="--")
    a.text(t_ret + 0.08, 0.55, f"back to its starting\nvalue at t = {t_ret:.2f}", color=CAT[1], fontsize=7.5)
    a.set_xlim(0, 4); a.set_xlabel("time"); a.set_ylabel("observed amplitude / initial amplitude")
    a.set_title("(a) True solution, coarsest mode", loc="left")
    a = ax[1]
    tt = np.arange(1, N_FRAMES + 1) * DT
    a.plot(tt, np.abs(truth), color=INK, lw=2, label="true solution")
    for j, c in enumerate(CS):
        a.plot(tt, np.abs(rolls[c]), color=CAT[j], lw=1.3, ls="-" if c * DT > t_ret else "--",
               label=f"{c} frame{'s' if c > 1 else ''} per call")
    a.set_yscale("log"); a.set_xlabel("time"); a.set_ylabel("observed amplitude (log)")
    a.set_title("(b) Rollouts of the best surrogates", loc="left")
    a = ax[2]
    durs = np.linspace(DT, 3, 200)
    a.plot(durs, h(durs), color=INK, lw=1.6, label="chunk trained from initial data")
    a.plot(durs, np.minimum(np.exp(-MU_BOUND * durs) * np.sqrt(1 + K * K), 1.6), color=INK2, lw=1, ls=":",
           label="bound from the PDE's damping")
    pg = [res["pooled_one_step"][float(T)] for T in recs]
    a.plot(recs, pg, color=CAT[0], lw=1.6, ls="--", label="one-step trained on records of this length")
    a.axhline(1, color=INK2, lw=0.8)
    a.set_ylim(0.7, 1.5); a.set_xlabel("chunk duration, or record duration (time)")
    a.set_ylabel("growth factor per call")
    a.set_title("(c) Growth per model call (stable below 1)", loc="left")
    a.legend(frameon=False, loc="upper right")
    for a in ax:
        style(a)
    h_, l_ = ax[1].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0), title="panel (b):",
               title_fontsize=7.5, alignment="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig("experiments/separation_example/figures/linear_theory.png", dpi=300)
    print("saved experiments/separation_example/figures/linear_theory.png")


if __name__ == "__main__":
    main()
