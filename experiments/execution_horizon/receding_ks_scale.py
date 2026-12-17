"""Receding-horizon execution on the 1D width-grid models (FFNO width 128, grids 32 and 128). No training.
Along a row the weights are fixed and only the number of calls changes.

  python experiments/execution_horizon/receding_ks_scale.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import rollout

torch.set_num_threads(4)
CS = (1, 2, 4, 8, 16)


@torch.no_grad()
def main():
    full = torch.load("data/ks_memno_nu0.1.pt")["test"][:, :26]
    out = {}
    for res in (32, 128):
        test = full[:, :, ::256 // res]
        truth = test[:, 4:]
        print(f"\n== FFNO width 128, {res} points: error at t = 2.5 (median over test trajectories, mean of 3 seeds), time-average in brackets")
        for c in CS:
            cells = []
            for h in [x for x in CS if x <= c]:
                e_end, e_avg = [], []
                for rd in sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c{c}_w128_s*")):
                    model, _ = load_run(rd, "cpu")
                    pred = rollout(model, test[:, 3:4], 22, 1, c, h=h)
                    err = (pred - truth).norm(dim=-1) / truth.norm(dim=-1)
                    e_end.append(float(err[:, 21].median())); e_avg.append(float(err.mean()))
                out[f"r{res}_c{c}_h{h}"] = dict(end=e_end, avg=e_avg)
                cells.append(f"h={h}: {np.mean(e_end):.3g} [{np.mean(e_avg):.3g}]")
            print(f"  trained on {c:2d}: " + "   ".join(cells), flush=True)
    json.dump(out, open("experiments/execution_horizon/results/receding_ks_scale.json", "w"), indent=1)


if __name__ == "__main__":
    main()
