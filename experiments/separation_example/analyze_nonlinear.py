"""Trained FFNOs on the nonlinear separation example (data/cosheat_nl.pt), same two regimes as analyze_linear.py.
For each run: the learned growth per call against amplitude next to the optimal surrogate, its fixed points,
and the median observed amplitude of 64 rollouts over 400 frames.

  python experiments/separation_example/analyze_nonlinear.py"""
import glob, json, math, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import rollout
from data.cosheat_nonlinear import Solver, profile
from eval.summarize import CAT, INK, INK2, style

torch.set_num_threads(1)
CS = (1, 2, 4, 8, 12, 16, 32)
COL = {1: CAT[0], 2: CAT[1], 4: CAT[2], 8: CAT[3], 12: CAT[6], 16: CAT[4], 32: CAT[5]}
ZS = np.geomspace(0.02, 2.5, 60)
TIMES = (5.0, 10.0, 20.0)
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})


def best_curves(meta):
    s = Solver(meta["nu"], meta["B"], meta["gamma"], 24, meta["dt"], substeps=50)
    tr = s.run(ZS[:, None] * profile(meta["k"], 24), 32)[:, :, 0]
    return {c: (tr[c] / ZS).tolist() for c in CS}


def crossings(z, g):
    g = np.asarray(g) - 1
    i = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
    return [float(z[j] - g[j] * (z[j + 1] - z[j]) / (g[j + 1] - g[j])) for j in i]


@torch.no_grad()
def learned_curve(model, S):
    x = torch.sin(2 * math.pi * torch.arange(S) / S)
    y = model(torch.tensor(ZS, dtype=torch.float32)[:, None, None] * x)[:, -1]
    return ((y * x).sum(-1) / (x * x).sum() / torch.tensor(ZS, dtype=torch.float32)).numpy()


@torch.no_grad()
def amp_curve(model, cfg, test):
    pred = rollout(model, test[:, :1], test.shape[1] - 1, cfg["k"], cfg["c"])
    x = torch.sin(2 * math.pi * torch.arange(test.shape[-1]) / test.shape[-1])
    return np.median(np.abs(((pred * x).sum(-1) / (x * x).sum()).numpy()), 0)


def main():
    d = torch.load("data/cosheat_nl.pt")
    meta, test = d["meta"], d["test"][:64]
    dt = meta["dt"]
    x = torch.sin(2 * math.pi * torch.arange(test.shape[-1]) / test.shape[-1])
    truth = np.median(np.abs(((test[:, 1:] * x).sum(-1) / (x * x).sum()).numpy()), 0)
    best = best_curves(meta)
    idx = [round(t / dt) - 1 for t in TIMES]
    out = dict(dt=dt, zs=ZS.tolist(), best=best, best_fixed={c: crossings(ZS, best[c]) for c in CS},
               truth_curve=truth.tolist(), truth_amp=[float(truth[i]) for i in idx], runs={})
    print("truth median |a_1| at t=" + ", ".join(f"{t:g}: {truth[i]:.3g}" for t, i in zip(TIMES, idx)))
    for reg in ("init", "rec3"):
        print(f"\n== {reg} ==")
        for c in CS:
            rs = []
            for rd in sorted(glob.glob(f"runs/cosheat_nl/r8_k1_c{c}_{reg}_s*")):
                if not os.path.exists(f"{rd}/model.pt"):
                    continue
                model, cfg = load_run(rd, "cpu")
                g = learned_curve(model, cfg["S"])
                a = amp_curve(model, cfg, test)
                rs.append(dict(run=rd, gain=g.tolist(), fixed=crossings(ZS, g), amp_curve=a.tolist(),
                               amp=[float(a[i]) for i in idx]))
            out["runs"][f"{reg}_c{c}"] = rs
            if rs:
                print(f"c={c:2d}: best fixed point {[round(v, 3) for v in out['best_fixed'][c]] if reg == 'init' else '-'} | "
                      f"learned fixed points " + " ".join(str([round(v, 3) for v in r["fixed"]]) for r in rs) +
                      " | median |a_1| at t=" + " ".join(f"{t:g}:" + "/".join(f"{r['amp'][j]:.3g}" for r in rs)
                                                         for j, t in enumerate(TIMES)))
    json.dump(out, open("experiments/separation_example/results/trained_nonlinear.json", "w"), indent=1)
    print("saved experiments/separation_example/results/trained_nonlinear.json")

    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4))
    tt = np.arange(1, len(truth) + 1) * dt
    for a, reg, title in ((ax[0], "init", "(a) Trained on initial data only"), (ax[2], "rec3", "(c) Trained on whole records")):
        a.plot(tt, truth, color=INK, lw=2, label="true solution")
        for c in CS:
            rs = out["runs"][f"{reg}_c{c}"]
            if not rs:
                continue
            curve = np.exp(np.mean([np.log(np.maximum(r["amp_curve"], 1e-30)) for r in rs], 0))
            a.plot(tt, curve, color=COL[c], lw=1.3, ls="--" if out["best_fixed"][c] else "-",
                   label=f"{c} frame{'s' if c > 1 else ''} per call")
        a.set_yscale("log"); a.set_xlabel("time"); a.set_ylabel("observed amplitude (median, log)")
        a.set_title(title, loc="left")
    a = ax[1]
    for c in (1, 4, 12):
        a.plot(ZS, best[c], color=COL[c], lw=1.6)
        for r in out["runs"].get(f"init_c{c}", []):
            a.plot(ZS, r["gain"], color=COL[c], lw=0.8, ls=":", alpha=0.9)
    a.plot([], [], color=INK2, lw=1.6, label="best possible")
    a.plot([], [], color=INK2, lw=0.8, ls=":", label="trained (3 seeds each)")
    a.axhline(1, color=INK2, lw=0.8)
    a.set_xscale("log"); a.set_xlabel("observed amplitude at the start of a call"); a.set_ylabel("growth factor per call")
    a.set_title("(b) Learned vs. best growth per call\n(1, 4 and 12 frames per call)", loc="left")
    a.legend(frameon=False, loc="lower left")
    for a in ax:
        style(a)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, loc="lower center", ncol=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("experiments/separation_example/figures/trained_nonlinear.png", dpi=300)
    print("saved experiments/separation_example/figures/trained_nonlinear.png")


if __name__ == "__main__":
    main()
