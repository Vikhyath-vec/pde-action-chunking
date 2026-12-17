"""Compute-error frontier on a band-limited metric that is comparable across grids.

A model trained on an R-point grid is rolled out on its own grid from frame 3. Prediction and truth are both
Fourier-truncated to a comparison band B and scored by nRMSE there, so a coarse model's aliasing counts against it.
Primary band: 32 points in 1D, 16^2 in 2D. Cost = seconds per call / c on one CPU thread (median of 15 calls).

  python src/eval/frontier.py --dim 1d   ->  experiments/ks_frontier/results/frontier_1d.json
  python src/eval/frontier.py --dim 2d   ->  experiments/ks_frontier/results/frontier_2d.json"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from models.models1d import rollout
from data.pde1d import fourier_resample
from eval.utils2d import load as load2d, lift as lift2d

T0, TE = 3, 25  # rollout from frame 3, scored through frame 25 (t = 2.5)
SEEDS_1D = 3  # seeds per 1D configuration
BANDS_1D = (32, 48, 64, 96, 128)
BANDS_2D = (16, 24, 32, 64)

nrmse1 = lambda p, y: (p - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-8)
nrmse2 = lambda p, y: (p - y).flatten(2).norm(dim=-1) / y.flatten(2).norm(dim=-1).clamp_min(1e-8)


def seconds(m, x, threads=1):
    """Median seconds for one model call, one CPU thread: 3 untimed calls then 15 timed."""
    torch.set_num_threads(threads)
    ts = []
    with torch.no_grad():
        for i in range(18):
            t = time.perf_counter(); m(x); d = time.perf_counter() - t
            if i >= 3:
                ts.append(d)
    return float(np.median(ts))


# 1D
def configs_1d():
    """(label, res, c, width, [run dirs]) for every 1D config on disk."""
    out = []
    for res in (32, 128):
        for c in (1, 2, 4, 8, 16):
            for w in (64, 128, 256):
                rds = sorted(glob.glob(f"runs/ks_memno_nu0.1/r{res}_k1_c{c}_w{w}_s*"))
                if rds:
                    out.append((f"r{res}_c{c}_w{w}", res, c, w, rds))
    for res in (48, 64, 96):
        for c in (1, 2, 4, 8):
            rds = sorted(glob.glob(f"runs/ks_memno_nu0.1_s384/r{res}_k1_c{c}_w128_s*"))
            if rds:
                out.append((f"r{res}_c{c}_w128", res, c, 128, rds))
    for res, w in ((48, 96), (96, 128)):  # U-Net, width matched to the FFNO parameter count
        for c in (1, 2, 4, 8):
            rds = sorted(glob.glob(f"runs/ks_memno_nu0.1_s384/r{res}_unet_k1_c{c}_unet_s*"))
            if rds:
                out.append((f"r{res}_c{c}_unet", res, c, w, rds))
    return out


@torch.no_grad()
def run_1d():
    full = torch.load("data/ks_memno_nu0.1_s384.pt")["test"][:, :TE + 1].float()   # (256, 26, 384)
    truth = {B: fourier_resample(full, B) for B in BANDS_1D}
    floors = {}  # perfect model on grid R, at band B
    for res in BANDS_1D:
        ps = full[..., ::384 // res]
        for B in BANDS_1D:
            if B <= res:
                e = nrmse1(fourier_resample(ps, B), truth[B])[:, T0 + 1:]
                floors[f"{res}_{B}"] = float(e[:, -1].median())
    out = {"_floors": floors}
    for label, res, c, w, rds in configs_1d():
        test = full[..., ::384 // res].contiguous()
        per_seed = {B: [] for B in BANDS_1D}
        per_seed["native"] = []
        gone = [rd for rd in rds if not os.path.exists(f"{rd}/model.pt")]
        if gone:  # weights no longer available
            print(f"  {label}: skipping {len(gone)} of {len(rds)} seeds, no model.pt", flush=True)
            rds = [rd for rd in rds if rd not in gone]
        if not rds:
            print(f"  {label}: SKIPPED ENTIRELY, no weights survive", flush=True)
            continue
        if len(rds) > SEEDS_1D:
            rds = rds[:SEEDS_1D]
        for rd in rds:
            model, _ = load_run(rd, "cpu")
            torch.set_num_threads(8)
            pred = rollout(model, test[:, T0:T0 + 1], TE - T0, 1, c)               # (256, 22, res)
            en = nrmse1(pred, test[:, T0 + 1:])  # native grid
            per_seed["native"] = per_seed.get("native", []) + [dict(end=float(en[:, -1].median()), avg=float(en.median(0).values.mean()))]
            for B in BANDS_1D:
                if B > res:
                    continue                                                       # band finer than the model's grid
                e = nrmse1(fourier_resample(pred, B), truth[B][:, T0 + 1:])
                per_seed[B].append(dict(end=float(e[:, -1].median()), avg=float(e.median(0).values.mean())))
        model, _ = load_run(rds[0], "cpu")
        call = seconds(model, torch.randn(1, 1, res))
        out[label] = dict(res=res, c=c, width=w, seeds=len(rds), call_ms=1e3 * call, frame_ms=1e3 * call / c,
                          bands={str(B): dict(end=float(np.mean([r["end"] for r in v])),
                                              avg=float(np.mean([r["avg"] for r in v])),
                                              end_seeds=[r["end"] for r in v],
                                              floor=floors.get(f"{res}_{B}"),
                                              floor_limited=(floors.get(f"{res}_{B}") is not None and
                                                             float(np.mean([r["end"] for r in v])) < 1.5 * floors[f"{res}_{B}"]))
                                 for B, v in per_seed.items() if v})
        b = out[label]["bands"]
        print(f"{label:16s} seeds {len(rds)}  {1e3 * call / c:7.3f} ms/frame  nat:{b['native']['end']:.4g}  " +
              "  ".join(f"B{B}:{b[str(B)]['end']:.4g}{'*' if b[str(B)]['floor_limited'] else ' '}" for B in BANDS_1D if str(B) in b), flush=True)
    json.dump(out, open("experiments/ks_frontier/results/frontier_1d.json", "w"), indent=1)
    print("\nsaved experiments/ks_frontier/results/frontier_1d.json")
    return out


# 2D
def configs_2d():
    out = []
    for res, tag in ((16, "r16"), (24, "r24_fourier")):
        for c in (1, 2, 4, 8):
            rds = sorted(glob.glob(f"runs/ns_memno_nu1e-5/{tag}_ffno2d_k1_c{c}_w64_s*"))
            if rds:
                out.append((f"r{res}_c{c}_w64", res, c, 64, rds))
    for res in (32, 64):
        for c in (1, 2, 4, 8):
            for w in (32, 64):
                rds = sorted(glob.glob(f"runs/ns_memno_nu1e-5/r{res}_ffno2d_k1_c{c}_w{w}_s*"))
                if rds:
                    out.append((f"r{res}_c{c}_w{w}", res, c, w, rds))
    return out


@torch.no_grad()
def run_2d():
    saved = torch.load("data/ns_memno_nu1e-5.pt")["test"].float()                  # (128, 33, 64, 64)
    truth = {B: (lift2d(saved.double(), B).float() if B != 64 else saved) for B in BANDS_2D}
    floors = {}
    for res in BANDS_2D:
        spectral = 64 % res != 0
        ps = lift2d(saved.double(), res).float() if spectral else saved[..., ::64 // res, ::64 // res]
        for B in BANDS_2D:
            if B <= res:
                p_ = lift2d(ps.double(), B).float() if B != res else ps
                floors[f"{res}_{B}"] = float(nrmse2(p_, truth[B]).median(0).values[T0 + 1:].mean())
    out = {"_floors": floors}
    for label, res, c, w, rds in configs_2d():
        spectral = 64 % res != 0
        test = (lift2d(saved.double(), res).float() if spectral else saved[..., ::64 // res, ::64 // res]).contiguous()
        per_seed = {B: [] for B in BANDS_2D}
        per_seed["native"] = []
        for rd in rds:
            model = load2d(rd)
            torch.set_num_threads(8)
            pred = torch.cat([rollout(model, test[i:i + 32, T0:T0 + 1], 33 - 1 - T0, 1, c) for i in range(0, len(test), 32)])
            en = nrmse2(pred, test[:, T0 + 1:])
            per_seed["native"] = per_seed.get("native", []) + [dict(end=float(en[:, -1].median()), avg=float(en.median(0).values.mean()),
                                                                     end_mean=float(en[:, -1].mean()), avg_mean=float(en.mean(1).mean()),
                                                                     avg_tmed=float(en.mean(1).median()))]
            for B in BANDS_2D:
                if B > res:
                    continue
                p = lift2d(pred.double(), B).float() if B != res else pred
                e = nrmse2(p, truth[B][:, T0 + 1:])
                per_seed[B].append(dict(end=float(e[:, -1].median()), avg=float(e.median(0).values.mean()),
                                        end_mean=float(e[:, -1].mean()), avg_mean=float(e.mean(1).mean()),
                                        avg_tmed=float(e.mean(1).median())))
        model = load2d(rds[0])
        call = seconds(model, torch.randn(1, 1, res, res))
        out[label] = dict(res=res, c=c, width=w, seeds=len(rds), call_ms=1e3 * call, frame_ms=1e3 * call / c,
                          bands={str(B): dict(end=float(np.mean([r["end"] for r in v])),
                                              avg=float(np.mean([r["avg"] for r in v])),
                                              avg_seeds=[r["avg"] for r in v],
                                              end_seeds=[r["end"] for r in v],
                                              end_mean=float(np.mean([r["end_mean"] for r in v])),
                                              avg_mean=float(np.mean([r["avg_mean"] for r in v])),
                                              avg_mean_seeds=[r["avg_mean"] for r in v],
                                              avg_tmed=float(np.mean([r["avg_tmed"] for r in v])),
                                              avg_tmed_seeds=[r["avg_tmed"] for r in v],
                                              floor=floors.get(f"{res}_{B}"),
                                              floor_limited=(floors.get(f"{res}_{B}") is not None and
                                                             float(np.mean([r["avg"] for r in v])) < 1.5 * floors[f"{res}_{B}"]))
                                 for B, v in per_seed.items() if v})
        b = out[label]["bands"]
        print(f"{label:16s} seeds {len(rds)}  {1e3 * call / c:8.3f} ms/frame  nat:{b['native']['avg']:.4g}  " +
              "  ".join(f"B{B}:{b[str(B)]['avg']:.4g}{'*' if b[str(B)]['floor_limited'] else ' '}" for B in BANDS_2D if str(B) in b), flush=True)
    json.dump(out, open("experiments/ks_frontier/results/frontier_2d.json", "w"), indent=1)
    print("\nsaved experiments/ks_frontier/results/frontier_2d.json")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dim", required=True, choices=("1d", "2d"))
    a = p.parse_args()
    run_1d() if a.dim == "1d" else run_2d()
