"""Diagnose what the joint-denoising decoder emits in one call from the true frame T0 (empty memory).

  spread      RMS over (trajectory, space) of the standard deviation across the c frames of a call
  const_frac  fraction of chunk energy in the time-constant mode (1.0 = one frame repeated c times)
  rms_ratio   RMS of the emitted chunk over RMS of the true chunk
  in_gain     relative output change for a 1% perturbation of the input frame, starting noise held fixed
  noise_gain  relative output change when only the sampler's starting noise is redrawn

  python experiments/joint_denoising/collapse.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.frontier import T0, TE
from joint_denoising.score import ARMS, D, build

RES, NTRAJ, EPS, SEED = 128, 128, 0.01, 0


def chunk_stats(X, c):
    """X: (B, c, S) -> (spread, const_frac, rms). spread and rms are scalars, const_frac a per-trajectory mean."""
    spread = float(X.std(dim=1, unbiased=False).pow(2).mean().sqrt())
    num = c * X.mean(dim=1).pow(2).sum(dim=-1)                      # (B,) energy in the time-constant mode
    den = X.pow(2).sum(dim=(1, 2)).clamp_min(1e-20)
    return spread, float((num / den).mean()), float(X.pow(2).mean().sqrt())


def rel(a, b):
    return float((a - b).flatten(1).norm(dim=1).mean() / b.flatten(1).norm(dim=1).mean().clamp_min(1e-20))


full = torch.load("data/ks_memno_nu0.1_s384.pt")["test"][:, :TE + 1].float()
test = full[..., ::384 // RES].contiguous()[:NTRAJ]
torch.set_num_threads(8)

out = {}
u0 = test[:, T0]                                                     # (B, S) the frame every rollout starts from
g = torch.Generator().manual_seed(SEED)
du = torch.randn(u0.shape, generator=g)
du = du * (EPS * u0.flatten(1).norm(dim=1) / du.flatten(1).norm(dim=1))[:, None]

for name, pat in ARMS:
    rds = sorted(glob.glob(f"{D}/{pat}_s*"))
    if not rds:
        print(f"  MISSING {name}"); continue
    rows = []
    for rd in rds:
        m, cfg = build(rd)
        c, diffuse = cfg["c"], bool(cfg.get("diffuse", 0))
        with torch.no_grad():
            torch.manual_seed(SEED); p = m.step(u0)[0]               # (B, c, S)
            torch.manual_seed(SEED); pd = m.step(u0 + du)[0]          # same starting noise, perturbed input
            torch.manual_seed(SEED + 1); pn = m.step(u0)[0]           # same input, redrawn starting noise
        sp, cf, rm = chunk_stats(p, c)
        rows.append(dict(spread=sp, const_frac=cf, rms=rm, in_gain=rel(pd, p) / EPS,
                         noise_gain=rel(pn, p) if diffuse else 0.0))
    tr_sp, tr_cf, tr_rm = chunk_stats(test[:, T0 + 1:T0 + 1 + c], c)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg.update(seeds=len(rows), per_seed=rows, truth_spread=tr_sp, truth_const_frac=tr_cf,
               truth_rms=tr_rm, spread_vs_truth=agg["spread"] / tr_sp, rms_vs_truth=agg["rms"] / tr_rm)
    out[name] = agg
    print(f"  {name:28s} spread {agg['spread']:.4f} ({100 * agg['spread_vs_truth']:6.2f}% of truth)  "
          f"const_frac {agg['const_frac']:.4f}  rms/truth {agg['rms_vs_truth']:.3f}  "
          f"in_gain {agg['in_gain']:.4f}  noise_gain {agg['noise_gain']:.4f}", flush=True)

print(f"\n  truth: spread {out[ARMS[0][0]]['truth_spread']:.4f}  "
      f"const_frac {out[ARMS[0][0]]['truth_const_frac']:.4f}")
json.dump(out, open("experiments/joint_denoising/results/collapse.json", "w"), indent=1)
print("wrote experiments/joint_denoising/results/collapse.json")
