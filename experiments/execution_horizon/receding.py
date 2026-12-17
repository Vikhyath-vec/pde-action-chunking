"""Receding-horizon execution without retraining: a model trained to predict c frames executes only the first h.
Also temporal ensembling (call every frame, average overlapping predictions).

  python experiments/execution_horizon/receding.py runs/ks22/r64_k1_c8_s0 [--device cpu]

Writes <run>/receding.json with the error curve and diverged fraction per execution mode, and the teacher-forced
per-position error eps_c(j)."""
import argparse, json, os
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import rollout, rollout_ensemble
from train.train1d import get_args, load_data, nrmse

_cache = {}


def test_set(cfg):
    key = (cfg["data"], cfg["res"], cfg["obs"], cfg["stride"])
    if key not in _cache:
        targs = get_args([f"--{kk}={vv}" for kk, vv in cfg.items() if kk in ("data", "res", "obs", "stride")])
        _cache[key] = load_data(targs)[1]
    return _cache[key]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no_ensemble", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    for rd in a.run_dirs:
        if a.skip_existing and os.path.exists(f"{rd}/receding.json"):
            continue
        if not os.path.exists(f"{rd}/model.pt"):
            continue
        model, cfg = load_run(rd, a.device)
        test = test_set(cfg).to(a.device)
        k, c, t0 = cfg["k"], cfg["c"], cfg["t0"]
        n = test.shape[1] - 1 - t0
        y = test[:, t0 + 1:]
        hs = sorted({h for h in [1, 2, 4, 8, 16, 32] if h <= c} | {c})
        modes = [(f"h{h}", lambda h=h: rollout(model, test[:, t0 - k + 1:t0 + 1], n, k, c, h)) for h in hs]
        if not a.no_ensemble and c > 1:
            modes.append(("ens", lambda: rollout_ensemble(model, test[:, t0 - k + 1:t0 + 1], n, k, c)))
        eps = np.load(f"{rd}/eval.npz")["eps"].tolist()
        out = dict(c=c, k=k, eps_profile=eps, pred_best_h=int(np.argmin(np.array(eps) / np.arange(1, c + 1)) + 1))
        for name, fn in modes:
            err = nrmse(fn(), y).cpu().numpy()
            out[name] = dict(median=np.median(err, 0).tolist(), frac_blow=float((err > 1).any(1).mean()))
        json.dump(out, open(f"{rd}/receding.json", "w"))
        m = len(out[f"h{c}"]["median"]) // 4
        print(f"{rd}: pred best h={out['pred_best_h']} | " + " ".join(
            f"{name}:{out[name]['median'][m - 1]:.4f}" + ("!" if out[name]["frac_blow"] > 0.5 else "")
            for name, _ in modes), flush=True)


if __name__ == "__main__":
    main()
