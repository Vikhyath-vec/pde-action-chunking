"""1D resolution ladder: grids 32 to 128, FFNO width 128, 1 / 2 / 4 / 8 frames per call, 3 seeds. Every checkpoint is
re-evaluated on the test set: error at t = 2.5, its time average, and the teacher-forced per-call error.
Grids 32 and 128 reuse the width-grid runs.

  python experiments/ks_scale/analyze_ladder.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from train.train1d import rollout, nrmse

CS, GRIDS = (1, 2, 4, 8), (32, 48, 64, 96, 128)
torch.set_num_threads(8)


@torch.no_grad()
def score(rd, test, c):
    model, _ = load_run(rd, "cpu")
    e = nrmse(rollout(model, test[:, 3:4], 22, 1, c), test[:, 4:26])
    eps = np.mean([nrmse(model(test[:, t:t + 1])[:, -1], test[:, t + c]).mean().item() for t in range(3, 26 - c)])
    return dict(avg=float(e.mean()), end=float(e[:, 21].median()), eps=float(eps))


def main():
    full = torch.load("data/ks_memno_nu0.1_s384.pt")["test"][:, :26]
    out, M = {}, lambda rs, k: float(np.mean([r[k] for r in rs]))
    for res in GRIDS:
        test = full[:, :, ::384 // res].contiguous()
        pat = "runs/ks_memno_nu0.1/r{res}_k1_c{c}_w128_s*" if res in (32, 128) else "runs/ks_memno_nu0.1_s384/r{res}_k1_c{c}_w128_s*"
        rows = {c: [score(rd, test, c) for rd in sorted(glob.glob(pat.format(res=res, c=c)))] for c in CS}
        assert all(len(v) == 3 for v in rows.values()), (res, {c: len(v) for c, v in rows.items()})
        out[res] = rows
        one = rows[1]
        best = min(CS[1:], key=lambda c: M(rows[c], "end"))
        print(f"\n== {res} points (one-step: at t=2.5 {M(one, 'end'):.4g}, time-avg {M(one, 'avg'):.4g}, per-call {M(one, 'eps'):.4g}); "
              f"best chunk {best} frames, gain {M(one, 'end') / M(rows[best], 'end'):.2f}", flush=True)
        for c in CS[1:]:
            rs = rows[c]
            print(f"  {c} frames: error / one-step at t=2.5 {M(rs, 'end') / M(one, 'end'):.2f} (seeds " + "/".join(f"{r['end']:.3g}" for r in rs)
                  + " vs " + "/".join(f"{r['end']:.3g}" for r in one) + f")  time-avg {M(rs, 'avg') / M(one, 'avg'):.2f}"
                  f"  | rule eps_c/(c eps_1) = {M(rs, 'eps') / M(one, 'eps') / c:.2f}", flush=True)
    json.dump(out, open("experiments/ks_scale/results/ladder.json", "w"), indent=1)
    print("\nsaved experiments/ks_scale/results/ladder.json")


if __name__ == "__main__":
    main()
