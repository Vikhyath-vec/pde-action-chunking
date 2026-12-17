"""Do long chunks fail because training trajectories are short? Models with 1, 8 and 16 frames per call trained on
all 51 frames vs the width-grid models trained on the first 26, at 32 and 128 points. Error at t = 2.5 and at the end,
relative to the one-step model with the same training length.

  python experiments/ks_controls/analyze_all_frames.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from train.train1d import rollout, nrmse

torch.set_num_threads(8)


@torch.no_grad()
def score(rd, test, c):
    model, _ = load_run(rd, "cpu")
    e = nrmse(rollout(model, test[:, 3:4], 47, 1, c), test[:, 4:])
    return dict(t25=float(e[:, 21].median()), end=float(e[:, 46].median()))


def main():
    full = torch.load("data/ks_memno_nu0.1_s384.pt")["test"]
    out, M = {}, lambda rs, k: float(np.mean([r[k] for r in rs]))
    for res in (32, 128):
        test = full[:, :, ::384 // res].contiguous()
        for name, pat in (("short", "runs/ks_memno_nu0.1/r{res}_k1_c{c}_w128_s*"), ("long", "runs/ks_memno_nu0.1_s384/r{res}_k1_c{c}_allframes_s*")):
            rows = {c: [score(rd, test, c) for rd in sorted(glob.glob(pat.format(res=res, c=c)))] for c in (1, 8, 16)}
            assert all(len(v) == 3 for v in rows.values())
            out[f"r{res}_{name}"] = rows
            print(f"\n== {res} points, trained on {'26' if name == 'short' else '51'} frames. One-step error: at t=2.5 {M(rows[1], 't25'):.4g}, at the end {M(rows[1], 'end'):.4g}", flush=True)
            for c in (8, 16):
                print(f"  {c:2d} frames: error / one-step at t=2.5 {M(rows[c], 't25') / M(rows[1], 't25'):.2f} (seeds " + "/".join(f"{r['t25']:.3g}" for r in rows[c])
                      + f"), at the end {M(rows[c], 'end') / M(rows[1], 'end'):.2f} (seeds " + "/".join(f"{r['end']:.3g}" for r in rows[c]) + ")", flush=True)
    json.dump(out, open("experiments/ks_controls/results/all_frames.json", "w"), indent=1)
    print("\nsaved experiments/ks_controls/results/all_frames.json")


if __name__ == "__main__":
    main()
