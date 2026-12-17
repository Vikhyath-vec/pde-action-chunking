"""The linear separation example plus cubic damping:
    u_t = nu u_xx + 2B cos(x) u - gamma u^3   on (0, pi), u = 0 at both ends,
observed through x = a_1. The PDE's only steady state is 0, but the best one-step surrogate has a nonzero fixed
point (a false steady state), and so does every chunk shorter than the transient. Longer chunks have none.

  python experiments/separation_example/nonlinear_theory.py"""
import json
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK, INK2, style
from data.cosheat_nonlinear import Solver, profile

NU, B, K, GAMMA, NM, DT = 1.0, 1.5, 1.0, 1.0, 48, 0.05
MU_BOUND = min(NU - B / 2, 4 * NU - 5 * B / 2)
N_FRAMES = 400
CS_PLOT = (1, 4, 8, 10, 16, 32)

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5})


def chunk_map(s, p, x, c):
    a = np.atleast_1d(x)[:, None] * p
    for _ in range(c):
        a = s.frame(a)
    return a[:, 0]


def rollout(s, p, x0, c, n=N_FRAMES):
    out, x = [], np.atleast_1d(float(x0))
    while len(out) < n:
        a = x[:, None] * p
        for _ in range(c):
            a = s.frame(a)
            out.append(a[0, 0])
        x = a[:, 0]
    return np.array(out[:n])


def main():
    s = Solver(NU, B, GAMMA, NM, DT, substeps=100)
    p = profile(K, NM)
    lin = Solver(NU, B, 0.0, NM, DT)
    h = lambda c: chunk_map(lin, p, 1.0, c)[0]                       # linear growth factor h(c dt)
    xs = np.concatenate([np.geomspace(1e-3, 0.1, 40), np.linspace(0.1, 5, 200)[1:]])
    traj = s.run(xs[:, None] * p, 32)[:, :, 0] / xs                  # (33, nx): H_r(x) / x
    fixed = {}
    for c in range(1, 33):
        v = traj[c] - 1
        i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        fixed[c] = [brentq(lambda x: chunk_map(s, p, x, c)[0] - x, xs[j], xs[j + 1], xtol=1e-12) for j in i]
    sup_ratio = {c: float(traj[c].max()) for c in range(1, 33)}
    lin_gain = {c: float(h(c)) for c in range(1, 33)}
    # one-step rollouts from a grid of starts (does every one converge to the false steady state?)
    x0 = np.concatenate([np.geomspace(1e-3, 1, 40), np.linspace(1, 8, 30)[1:]])
    x = x0.copy()
    for _ in range(600):
        x = chunk_map(s, p, x, 1)
    truth = s.run(np.array([[1.0]]) * p, N_FRAMES)[1:, 0, 0]
    rolls = {c: rollout(s, p, 1.0, c) for c in CS_PLOT}
    res = dict(nu=NU, B=B, k=K, gamma=GAMMA, dt=DT, mu_bound=MU_BOUND, amplitude_cap_one_frame=float(1 / np.sqrt(GAMMA * DT)),
               fixed_points={c: v for c, v in fixed.items() if v}, longest_chunk_with_fixed_point=max(c for c, v in fixed.items() if v),
               sup_growth_per_call=sup_ratio, linear_growth_per_call=lin_gain,
               one_step_from_grid_after_600=[float(x.min()), float(x.max())],
               amplitude_from_1={c: {t: float(rolls[c][round(t / DT) - 1]) for t in (5, 10, 20)} for c in CS_PLOT},
               truth_from_1={t: float(truth[round(t / DT) - 1]) for t in (5, 10, 20)})
    json.dump(res, open("experiments/separation_example/results/nonlinear_theory.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("sup_growth_per_call", "linear_growth_per_call")}, indent=1))
    print("sup growth per call == linear growth (max diff):", max(abs(sup_ratio[c] - lin_gain[c]) for c in sup_ratio))

    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.3))
    a = ax[0]
    for j, c in enumerate(CS_PLOT[:-1]):
        a.plot(xs, traj[c], color=CAT[j], lw=1.5, label=f"{c} frame{'s' if c > 1 else ''} per call")
        for xf in fixed[c]:
            a.plot([xf], [1], "o", color=CAT[j], ms=5, mec="white", mew=0.8, zorder=4)
    a.axhline(1, color=INK2, lw=0.8, ls=":")
    a.set_xscale("log"); a.set_xlim(1e-3, 5)
    a.set_xlabel("observed amplitude at the start of a call"); a.set_ylabel("growth factor per call")
    a.set_title("(a) Best surrogates: growth per call", loc="left")
    a.text(0.0013, 0.62, "dots: fixed points\n(false steady states)", fontsize=7.5, color=INK2)
    a = ax[1]
    tt = np.arange(1, N_FRAMES + 1) * DT
    a.plot(tt, truth, color=INK, lw=2, label="true solution")
    for j, c in enumerate(CS_PLOT):
        a.plot(tt, np.abs(rolls[c]), color=CAT[j], lw=1.3, ls="--" if fixed[c] else "-")
    a.set_yscale("log"); a.set_xlabel("time"); a.set_ylabel("observed amplitude (log)")
    a.set_title("(b) Rollouts from amplitude 1", loc="left")
    a = ax[2]
    cs = np.arange(1, 13)
    a.plot(cs * DT, [fixed[c][0] if fixed[c] else 0 for c in cs], color=INK, lw=1.5, marker="o", ms=4, mec="white", mew=0.6)
    a.set_xlabel("chunk duration (time)"); a.set_ylabel("amplitude of the false steady state")
    a.set_title("(c) Only chunks shorter than the\ntransient have a false steady state", loc="left")
    for a in ax:
        style(a)
    hs, ls = [], []
    for j, c in enumerate(CS_PLOT):
        hs.append(plt.Line2D([], [], color=CAT[j], lw=1.5)); ls.append(f"{c} frame{'s' if c > 1 else ''} per call")
    hs.append(plt.Line2D([], [], color=INK, lw=2)); ls.append("true solution")
    fig.legend(hs, ls, frameon=False, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("experiments/separation_example/figures/nonlinear_theory.png", dpi=300)
    print("saved experiments/separation_example/figures/nonlinear_theory.png")


if __name__ == "__main__":
    main()
