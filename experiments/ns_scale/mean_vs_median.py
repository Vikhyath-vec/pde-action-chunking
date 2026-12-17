"""Mean vs median over test trajectories of the 64 x 64 rollout error, per seed, for one-step and chunked models.

  python experiments/ns_scale/mean_vs_median.py"""
import glob, json, sys
import numpy as np, torch
sys.path[:0] = ["src", "experiments"]
from models.models1d import rollout
from eval.utils2d import load as load2d

T0 = 3
nrmse2 = lambda p, y: (p - y).flatten(2).norm(dim=-1) / y.flatten(2).norm(dim=-1).clamp_min(1e-8)

torch.set_num_threads(8)
saved = torch.load("data/ns_memno_nu1e-5.pt")["test"].float()
out = {}
for c in (1, 2, 4, 8):
    rds = sorted(glob.glob(f"runs/ns_memno_nu1e-5/r64_ffno2d_k1_c{c}_w64_s*"))
    per = []
    for rd in rds:
        model = load2d(rd)
        pred = torch.cat([rollout(model, saved[i:i + 32, T0:T0 + 1], 33 - 1 - T0, 1, c)
                          for i in range(0, len(saved), 32)])
        e = nrmse2(pred, saved[:, T0 + 1:])          # (ntraj, time)
        per_traj = e.mean(1)                          # average over time, one number per trajectory
        per.append(dict(run=rd.split("/")[-1], mean=float(per_traj.mean()), median=float(per_traj.median())))
        print(f"c={c} {per[-1]['run']}  mean {per[-1]['mean']:.5g}  median {per[-1]['median']:.5g}", flush=True)
    out[c] = per
json.dump(out, open("experiments/ns_scale/results/mean_vs_median_64.json", "w"), indent=1)

print("\n=== cell summary, 64^2 width 64 ===")
for c, per in out.items():
    mn = np.mean([p["mean"] for p in per]); md = np.mean([p["median"] for p in per])
    print(f"  c={c}  n={len(per)}  mean {mn:.5g}  median {md:.5g}  mean/median {mn/md:.3f}")
b1 = out[1]
for c in (2, 4, 8):
    rm = np.mean([p["mean"] for p in out[c]]) / np.mean([p["mean"] for p in b1])
    rd_ = np.mean([p["median"] for p in out[c]]) / np.mean([p["median"] for p in b1])
    print(f"  c{c}/c1   mean ratio {rm:.3f}   median ratio {rd_:.3f}")
print("\n=== per-seed c8/c1, pairing seed to seed ===")
for i in range(min(len(out[1]), len(out[8]))):
    rm = out[8][i]["mean"] / out[1][i]["mean"]; rd_ = out[8][i]["median"] / out[1][i]["median"]
    print(f"  seed {i}  mean ratio {rm:.3f}   median ratio {rd_:.3f}")
