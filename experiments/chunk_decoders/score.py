"""Score the chunk decoders (flow map, linear head, joint refinement) and the matched-pipeline frontier models on the
same metric and cost axis as src/eval/frontier.py: roll out from frame 3 through frame 25, error on the native grid
and band-limited, median over the 256 test trajectories, mean over seeds. Cost is seconds per call / c on one CPU
thread. Models trained with a last-frame-only loss are not scored.

  python experiments/chunk_decoders/score.py"""
import argparse, glob, json, os, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from models.models1d import MemFFNO1d, FlowMemFFNO1d, CoupledChunkFFNO1d, rollout_mem
from data.pde1d import fourier_resample
from eval.frontier import seconds, BANDS_1D, T0, TE, nrmse1


def load_mem_run(rd):
    """Rebuild a MemFFNO1d / FlowMemFFNO1d / CoupledChunkFFNO1d from its config.json and load its weights."""
    cfg = json.load(open(f"{rd}/config.json"))
    kw = dict(S=cfg["S"], h=cfg["h"], n_layers=cfg["n_layers"], scale=cfg["scale"], memory=cfg["memory"],
              mem_pos=None if cfg.get("mem_pos", -1) < 0 else cfg["mem_pos"])
    if cfg.get("flow"):
        model = FlowMemFFNO1d(tau=cfg["c"], **kw)
    elif cfg.get("refine", 0):
        model = CoupledChunkFFNO1d(c=cfg["c"], refine=cfg["refine"], mix=cfg["mix"],
                                   r_layers=cfg.get("r_layers", 1), **kw)
    else:
        model = MemFFNO1d(c=cfg["c"], **kw)
    model.load_state_dict(torch.load(f"{rd}/model.pt", map_location="cpu"))
    model.requires_grad_(False)
    return model.eval(), cfg


def sweep_runs(path, D="runs/ks_memno_nu0.1_s384"):
    """Run dirs trained by the plain (linear-head) lines of a train_memory.py sweep file."""
    out = set()
    for line in open(path):
        a = line.split()
        if not a or a[0].startswith("#"):
            continue
        get = lambda k, d: a[a.index(k) + 1] if k in a else d
        out.add(f"{D}/r{get('--res', '32')}_mem{get('--memory', 'lstm')}_c{get('--c', '1')}_{get('--tag', '')}_s{get('--seed', '0')}")
    return out


def cells():
    """(label, res, c, width, [run dirs]) for every scored model on disk."""
    out, D = [], "runs/ks_memno_nu0.1_s384"
    memory = sweep_runs("experiments/ks_controls/sweeps/memory.txt")
    linear = sweep_runs("experiments/chunk_decoders/sweeps/linear_head.txt")
    matched = sweep_runs("experiments/ks_frontier/sweeps/frontier.txt")
    for res in (48, 128):
        for mem in ("none", "s4d"):
            for pos in ("", "_pos0"):
                for c in (4, 8):
                    for w in (64, 128):
                        rds = sorted(glob.glob(f"{D}/r{res}_mem{mem}_flow{pos}_c{c}_w{w}_s*"))
                        if rds:
                            out.append((f"r{res}_flow{c}_{mem}{pos}_w{w}", res, c, w, rds))
    for res in (48, 128):  # per-frame memory baselines, width 128
        for mem in ("none", "s4d"):
            rds = [r for r in sorted(glob.glob(f"{D}/r{res}_mem{mem}_c1_w128_s*")) if r in memory]
            if rds:
                out.append((f"r{res}_mem1_{mem}_w128", res, 1, 128, rds))
    for res in (48, 128):  # linear-head chunk decoder
        for mem in ("none", "s4d"):
            for c in (4, 8):
                for w in (64, 128):
                    rds = [r for r in sorted(glob.glob(f"{D}/r{res}_mem{mem}_c{c}_w{w}_s*")) if r in linear]
                    if rds:
                        out.append((f"r{res}_linear{c}_{mem}_w{w}", res, c, w, rds))
    for res in (48, 128):  # joint refinement and its no-mixing control
        for mem in ("none", "s4d"):
            for K in (1, 2, 3):
                for mix in ("none", "conv", "attn"):
                    for c in (4, 8):
                        for w in (64, 128):
                            rds = sorted(glob.glob(f"{D}/r{res}_mem{mem}_ref{K}{mix}_c{c}_w{w}_s*"))
                            if rds:
                                out.append((f"r{res}_refine{c}_{mix}{K}_{mem}_w{w}", res, c, w, rds))
    for res in (48, 64, 128):  # supervision stopped at frame 26
        for c in (1, 2, 4, 8):
            rds = sorted(glob.glob(f"{D}/r{res}_memnone_c{c}_w128_frames26_s*"))
            if rds:
                out.append((f"r{res}_frames26c{c}_w128", res, c, 128, rds))
    for res in (32, 48, 64, 96, 128):  # the 1D frontier in the same pipeline
        for c in (1, 2, 4, 8, 16):
            for w in (64, 128, 256):
                rds = [r for r in sorted(glob.glob(f"{D}/r{res}_memnone_c{c}_w{w}_s*")) if r in matched]
                if rds:
                    out.append((f"r{res}_chunk{c}_w{w}", res, c, w, rds))
    return out


@torch.no_grad()
def main(only="", out_path="experiments/chunk_decoders/results/scores.json"):
    full = torch.load("data/ks_memno_nu0.1_s384.pt")["test"][:, :TE + 1].float()        # (256, 26, 384)
    truth = {B: fourier_resample(full, B) for B in BANDS_1D}
    floors = json.load(open("experiments/ks_frontier/results/frontier_1d.json"))["_floors"]
    out = {"_floors": floors}
    sel = [x for x in cells() if only in x[0]]
    print(f"{len(sel)} cells" + (f" matching {only!r}" if only else ""), flush=True)
    for label, res, c, w, rds in sel:
        test = full[..., ::384 // res].contiguous()
        per_seed = {B: [] for B in BANDS_1D}
        per_seed["native"] = []
        per_pos, per_frame = [], []
        for rd in rds:
            model, cfg = load_mem_run(rd)
            torch.set_num_threads(8)
            pred = rollout_mem(model, test[:, T0], TE - T0)                             # (256, 22, res)
            en = nrmse1(pred, test[:, T0 + 1:])
            per_seed["native"].append(dict(end=float(en[:, -1].median()), avg=float(en.median(0).values.mean())))
            per_frame.append(en.median(0).values.tolist())              # (22,) error against rollout time
            nb = en.shape[1] // c                                       # complete calls only, so every position
            if c > 1 and nb:                                            # gets the same set of call indices
                eb = en[:, :nb * c].reshape(en.shape[0], nb, c).median(0).values   # (nb, c)
                per_pos.append(eb.mean(0).tolist())                     # mean over calls -> (c,)
            for B in BANDS_1D:
                if B > res:
                    continue
                e = nrmse1(fourier_resample(pred, B), truth[B][:, T0 + 1:])
                per_seed[B].append(dict(end=float(e[:, -1].median()), avg=float(e.median(0).values.mean())))
        model, _ = load_mem_run(rds[0])
        call = seconds(model, torch.randn(1, 1, res))
        cfg0 = json.load(open(f"{rds[0]}/config.json"))
        out[label] = dict(res=res, c=c, width=w, seeds=len(rds), runs=rds,
                          flow=bool(cfg0.get("flow")), memory=cfg0["memory"], mem_pos=cfg0.get("mem_pos", -1),
                          call_ms=1e3 * call, frame_ms=1e3 * call / c,
                          params=sum(p.numel() for p in model.parameters()),
                          bands={str(B): dict(end=float(np.mean([r["end"] for r in v])),
                                              avg=float(np.mean([r["avg"] for r in v])),
                                              end_seeds=[r["end"] for r in v],
                                              floor=floors.get(f"{res}_{B}"),
                                              floor_limited=(floors.get(f"{res}_{B}") is not None and
                                                             float(np.mean([r["end"] for r in v])) < 1.5 * floors[f"{res}_{B}"]))
                                 for B, v in per_seed.items() if v},
                          per_pos=np.mean(per_pos, axis=0).tolist() if per_pos else None,
                          per_frame=np.mean(per_frame, axis=0).tolist())
        b = out[label]["bands"]
        print(f"{label:26s} seeds {len(rds)}  {1e3 * call / c:7.3f} ms/frame  nat:{b['native']['end']:.4g}  " +
              "  ".join(f"B{B}:{b[str(B)]['end']:.4g}{'*' if b[str(B)]['floor_limited'] else ' '}"
                        for B in BANDS_1D if str(B) in b), flush=True)
        if out[label]["per_pos"]:
            pp = out[label]["per_pos"]
            print(f"{'':26s} pos0..{c - 1}: " + " ".join(f"{x:.4g}" for x in pp) +
                  f"   last/first {pp[-1] / pp[0]:.3f}", flush=True)
    os.makedirs("results", exist_ok=True)
    if only and os.path.exists(out_path):  # merge a partial run into existing scores
        prev = json.load(open(out_path))
        prev.update(out)
        out = prev
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="score only cells whose label contains this substring")
    ap.add_argument("--out", default="experiments/chunk_decoders/results/scores.json")
    a = ap.parse_args()
    main(a.only, a.out)
