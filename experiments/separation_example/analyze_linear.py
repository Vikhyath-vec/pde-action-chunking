"""Trained FFNOs on the linear separation example (data/cosheat.pt, observed mode on 8 points).

Two training regimes, seeds 0-2:
  init  trained on frames 0..c only (initial data -> first chunk)
  rec3  trained on all windows of records of 3 time units

For each run: the learned per-call gain next to the optimal gain, and the rollout amplitude and error over 400 frames.

  python experiments/separation_example/analyze_linear.py"""
import glob, json, math, os, sys
import numpy as np
import torch
from scipy.linalg import expm
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import rollout

torch.set_num_threads(1)
CS = (1, 2, 4, 8, 12, 16, 32)
REGIMES = ("init", "rec3")
TIMES = (1.0, 2.0, 5.0, 10.0, 20.0)


def theory(meta):
    nm, nu, b, k, dt = meta["n_modes"], meta["nu"], meta["B"], meta["k"], meta["dt"]
    n = np.arange(1, nm + 1)
    L = np.diag(-nu * n ** 2.0) + b * (np.eye(nm, k=1) + np.eye(nm, k=-1))
    p = np.zeros(nm); p[0], p[1] = 1.0, k
    h = lambda t: float((expm(t * L) @ p)[0])
    hs = np.array([h(j * dt) for j in range(0, 61 + 32)])
    out = {}
    for c in CS:
        t = np.arange(0, 61 - c)  # rec3: windows starting at frames 0..60-c
        out[c] = dict(init=hs[c], rec3=float(np.sum(hs[t] * hs[t + c]) / np.sum(hs[t] ** 2)))
    return out


@torch.no_grad()
def manifold_gain(model, S, zs=(0.5, 1.0, 2.0)):
    x = torch.sin(2 * math.pi * torch.arange(S) / S)
    g = []
    for z in zs:
        y = model((z * x)[None, None])[0, -1]
        g.append(float((y * x).sum() / (x * x).sum()) / z)
    return g


@torch.no_grad()
def roll(model, cfg, test):
    pred = rollout(model, test[:, :1], test.shape[1] - 1, cfg["k"], cfg["c"])
    n0 = test[:, 0].norm(dim=-1, keepdim=True)
    amp = (pred.norm(dim=-1) / n0).numpy()
    err = ((pred - test[:, 1:]).norm(dim=-1) / n0).numpy()
    return amp, err


def main():
    d = torch.load("data/cosheat.pt")
    meta, test = d["meta"], d["test"][:64]
    th = theory(meta)
    dt = meta["dt"]
    truth = (test[:, 1:].norm(dim=-1) / test[:, :1].norm(dim=-1)).numpy()
    idx = [round(t / dt) - 1 for t in TIMES]
    out = dict(theory={c: th[c] for c in CS}, times=TIMES, dt=dt, truth_curve=np.median(truth, 0).tolist(),
               truth_amp=[float(np.median(truth[:, i])) for i in idx], runs={})
    print("truth amplitude at t=" + ", ".join(f"{t:g}: {a:.3g}" for t, a in zip(TIMES, out["truth_amp"])))
    for reg in REGIMES:
        print(f"\n== {reg} ==")
        for c in CS:
            rs = []
            for rd in sorted(glob.glob(f"runs/cosheat/r8_k1_c{c}_{reg}_s*")):
                if not os.path.exists(f"{rd}/model.pt"):
                    continue
                model, cfg = load_run(rd, "cpu")
                g = manifold_gain(model, cfg["S"])
                amp, err = roll(model, cfg, test)
                rs.append(dict(run=rd, gain=g, amp=[float(np.median(amp[:, i])) for i in idx],
                               err=[float(np.median(err[:, i])) for i in idx], err_max=float(np.median(err.max(1))),
                               amp_curve=np.median(amp, 0).tolist(), err_curve=np.median(err, 0).tolist(),
                               finite=float(np.isfinite(amp[:, -1]).mean())))
            out["runs"][f"{reg}_c{c}"] = rs
            gm = np.mean([r["gain"][1] for r in rs])
            print(f"c={c:2d} gain learned {gm:.4f} (z=0.5/1/2 seed0: " + "/".join(f"{x:.4f}" for x in rs[0]["gain"]) +
                  f") theory {th[c][reg]:.4f} | per-frame learned {np.sign(gm) * abs(gm) ** (1 / c):.5f}"
                  f" | amp t=" + " ".join(f"{t:g}:{np.median([r['amp'][j] for r in rs]):.3g}" for j, t in enumerate(TIMES)) +
                  f" | abs err t=20 {np.median([r['err'][-1] for r in rs]):.3g} max {np.median([r['err_max'] for r in rs]):.3g}")
    json.dump(out, open("experiments/separation_example/results/trained_linear.json", "w"), indent=1)
    print("saved experiments/separation_example/results/trained_linear.json")


if __name__ == "__main__":
    main()
