"""Chunking at scale in 1D (KS, viscosity 0.1): for each width, grid and chunk length, rollout error at and up to
t = 2.5, the teacher-forced per-call error, and the per-frame rule eps_c / (c eps_1) against the measured ratio.

  python experiments/ks_scale/analyze_width_grid.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from scipy.stats import mannwhitneyu

CS = (1, 2, 4, 8, 16)
torch.set_num_threads(4)


@torch.no_grad()
def per_call(model, test, c):
    e = [((model(test[:, t:t + 1])[:, -1] - test[:, t + c]).norm(dim=-1) / test[:, t + c].norm(dim=-1)).mean().item()
         for t in range(3, 26 - c)]
    return float(np.mean(e))


def main():
    full = torch.load("data/ks_memno_nu0.1.pt")["test"][:, :26]
    out = {}
    for h in (128, 64):
        for res in (32, 128):
            test = full[:, :, ::256 // res]
            rows = {}
            for c in CS:
                rs = []
                for rd in sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c{c}_w{h}_s*")):
                    e = np.load(rd + "/eval.npz")["err"]
                    model, _ = load_run(rd, "cpu")
                    rs.append(dict(avg=float(e[:, :22].mean()), end=float(np.median(e[:, 21])), eps=per_call(model, test, c)))
                rows[c] = rs
            out[f"w{h}_r{res}"] = rows
            one = rows[1]
            print(f"\n== FFNO width {h}, {res} points (one-step: time-avg {np.mean([r['avg'] for r in one]):.4g}, "
                  f"at t=2.5 {np.mean([r['end'] for r in one]):.4g}, per-call {np.mean([r['eps'] for r in one]):.4g})")
            for c in CS[1:]:
                rs = rows[c]
                ra, re_ = np.mean([r["avg"] for r in rs]) / np.mean([r["avg"] for r in one]), np.mean([r["end"] for r in rs]) / np.mean([r["end"] for r in one])
                rule = np.mean([r["eps"] for r in rs]) / np.mean([r["eps"] for r in one]) / c
                p = mannwhitneyu([r["end"] for r in rs], [r["end"] for r in one]).pvalue
                print(f"  {c:2d} frames: error / one-step  time-avg {ra:.2f}  at t=2.5 {re_:.2f} (p {p:.2g}; seeds "
                      + "/".join(f"{r['end']:.3g}" for r in rs) + " vs " + "/".join(f"{r['end']:.3g}" for r in one)
                      + f")  | rule eps_c/(c eps_1) = {rule:.2f}  eps_c/eps_1 = {rule * c:.1f}")
    json.dump(out, open("experiments/ks_scale/results/width_grid.json", "w"), indent=1)
    print("\nsaved experiments/ks_scale/results/width_grid.json")


if __name__ == "__main__":
    main()
