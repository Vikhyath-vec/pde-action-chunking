"""Re-time every model of the compute-error frontier at several batch sizes and retrace the frontier at each,
with the errors held fixed. Checks that frontier membership is not an artefact of batch-1 timing.

  python experiments/inference_cost/batch_cost.py --dim 1d"""
import argparse, json, time
import numpy as np
import torch
import sys; sys.path.insert(0, "src")
sys.path[:0] = ["src", "experiments"]
from eval.frontier import configs_1d, configs_2d
from eval.dynamics import load_run
from eval.utils2d import load as load2d

BATCHES = {"1d": (1, 8, 64), "2d": (1, 8, 32)}


def seconds(m, x, reps):
    torch.set_num_threads(1)
    ts = []
    with torch.no_grad():
        for i in range(reps + 3):
            t = time.perf_counter(); m(x); d = time.perf_counter() - t
            if i >= 3:
                ts.append(d)
    return float(np.median(ts))


def frontier(pts):
    out, best = [], np.inf
    for cost, err, lab in sorted(pts):
        if err < best:
            out.append(lab); best = err
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", required=True, choices=("1d", "2d"))
    p.add_argument("--metric", default="native")
    a = p.parse_args()
    scored = json.load(open(f"experiments/ks_frontier/results/frontier_{a.dim}.json"))
    scored.pop("_floors")
    cfgs = configs_1d() if a.dim == "1d" else configs_2d()
    batches = BATCHES[a.dim]

    out = {}
    for label, res, c, w, rds in cfgs:
        if label not in scored:
            continue
        model = load_run(rds[0], "cpu")[0] if a.dim == "1d" else load2d(rds[0])
        row = {}
        for B in batches:
            x = torch.randn(B, 1, res) if a.dim == "1d" else torch.randn(B, 1, res, res)
            row[B] = 1e3 * seconds(model, x, 15 if B == 1 else 7) / (c * B)   # ms per simulated frame
        out[label] = row
        print(f"{label:16s} " + "  ".join(f"B{B}: {row[B]:8.4f}" for B in batches), flush=True)

    key = "end" if a.dim == "1d" else "avg"
    err = {l: scored[l]["bands"][a.metric][key] for l in out}
    print(f"\n=== frontier on the {a.metric} metric, retraced at each batch size ===")
    fronts = {}
    for B in batches:
        f = frontier([(out[l][B], err[l], l) for l in out])
        fronts[B] = f
        ch = sum(1 for l in f if int(l.split('_c')[1].split('_')[0]) >= 2)
        print(f"  batch {B:3d}: {len(f)} points, {ch} chunked -> {', '.join(f)}")
    base = set(fronts[batches[0]])
    for B in batches[1:]:
        d = set(fronts[B])
        print(f"  batch {B} vs batch 1: {'IDENTICAL' if d == base else 'joins ' + str(sorted(d - base)) + ', drops ' + str(sorted(base - d))}")
    json.dump({"ms_per_frame": {l: {str(k): v for k, v in r.items()} for l, r in out.items()},
               "frontier": {str(B): f for B, f in fronts.items()}, "metric": a.metric},
              open(f"experiments/inference_cost/results/batch_cost_{a.dim}.json", "w"), indent=1)
    print(f"\nsaved results/p1_batch_{a.dim}.json")


if __name__ == "__main__":
    main()
