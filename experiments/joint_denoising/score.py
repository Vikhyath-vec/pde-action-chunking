"""Score the joint-denoising and refinement decoders with the same metric as experiments/chunk_decoders/score.py:
roll out from frame 3 to frame 25, native grid, median over the 256 test trajectories, mean over seeds.

  python experiments/joint_denoising/score.py"""
import glob, json, sys, time
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from models.models1d import MemFFNO1d, CoupledChunkFFNO1d, DiffusionChunkFFNO1d, rollout_mem
from eval.frontier import T0, TE, nrmse1

D = "runs/ks_memno_nu0.1_s384"
ARMS = [("denoise D=1, bidirectional", "r128_memnone_dif1attnbi_c8_w64"),
        ("denoise D=2, bidirectional", "r128_memnone_dif2attnbi_c8_w64"),
        ("denoise D=4, bidirectional", "r128_memnone_dif4attnbi_c8_w64"),
        ("denoise D=4, causal",        "r128_memnone_dif4attncau_c8_w64"),
        ("denoise D=1, chunk positions", "r128_memnone_dif1attnbicpos_c8_w64"),
        ("denoise D=4, chunk positions", "r128_memnone_dif4attnbicpos_c8_w64"),
        ("refine K=4, attn, bidir",    "r128_memnone_ref4attn_c8_w64"),
        ("refine K=4, attn, causal",   "r128_memnone_ref4attncau_c8_w64"),
        ("refine K=4, no mixing",      "r128_memnone_ref4none_c8_w64"),
        ("linear head, K=0",           "r128_memnone_c8_w64")]


def build(rd):
    cfg = json.load(open(f"{rd}/config.json"))
    kw = dict(S=cfg["S"], h=cfg["h"], n_layers=cfg["n_layers"], scale=cfg["scale"], memory=cfg["memory"],
              mem_pos=None if cfg.get("mem_pos", -1) < 0 else cfg["mem_pos"])
    if cfg.get("diffuse", 0):
        m = DiffusionChunkFFNO1d(c=cfg["c"], steps=cfg["diffuse"], mix=cfg["mix"],
                                 causal=cfg.get("causal", False),
                                 chunk_pos=cfg.get("chunk_pos", False), **kw)
    elif cfg.get("refine", 0):
        m = CoupledChunkFFNO1d(c=cfg["c"], refine=cfg["refine"], mix=cfg["mix"],
                               r_layers=cfg.get("r_layers", 1), causal=cfg.get("causal", False), **kw)
    else:
        m = MemFFNO1d(c=cfg["c"], **kw)
    m.load_state_dict(torch.load(f"{rd}/model.pt", map_location="cpu"))
    return m.requires_grad_(False).eval(), cfg


def call_ms(m, res):
    """Median ms for one model call on one CPU thread, through step() so sampling is included."""
    torch.set_num_threads(1)
    x, ts = torch.randn(1, res), []
    with torch.no_grad():
        for i in range(18):
            t = time.perf_counter(); m.step(x); d = time.perf_counter() - t
            if i >= 3:
                ts.append(d)
    return 1e3 * float(np.median(ts))


def main():
    full = torch.load("data/ks_memno_nu0.1_s384.pt")["test"][:, :TE + 1].float()
    test = full[..., ::384 // 128].contiguous()
    out = {}
    for name, pat in ARMS:
        rds = sorted(glob.glob(f"{D}/{pat}_s*"))
        if not rds:
            print(f"  MISSING {name}"); continue
        ends, params = [], None
        for rd in rds:
            m, cfg = build(rd)
            params = sum(p.numel() for p in m.parameters())
            torch.set_num_threads(8)
            pred = rollout_mem(m, test[:, T0], TE - T0)
            en = nrmse1(pred, test[:, T0 + 1:])
            ends.append(float(en[:, -1].median()))
        m, cfg = build(rds[0])
        ms = call_ms(m, 128)
        out[name] = dict(end=float(np.mean(ends)), sd=float(np.std(ends, ddof=1)), seeds=len(ends),
                         end_seeds=ends, call_ms=ms, frame_ms=ms / cfg["c"], params=params, runs=rds)
        print(f"  {name:28s} {np.mean(ends):.5f} +/- {np.std(ends, ddof=1):.5f}   "
              f"{ms / cfg['c']:6.2f} ms/frame   {params:,} params", flush=True)
    json.dump(out, open("experiments/joint_denoising/results/scores.json", "w"), indent=1)
    print("\nwrote experiments/joint_denoising/results/scores.json")


if __name__ == "__main__":
    main()
