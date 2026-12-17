"""Generate 1D trajectory datasets.

  python src/data/generate.py --pde ks --nu 0.1 --name ks_nu0.1

Saves data/<name>.pt with train (N, T+1, S), test and meta. Solved on --nx points, stored on --save_nx."""
import argparse
import json
import os
import time
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from data.pde1d import ETDRK4, ic_memno_ks, ic_grf, ic_random_fourier

p = argparse.ArgumentParser()
p.add_argument("--pde", default="ks", choices=["ks", "burgers", "heat", "kdvb", "nik"])
p.add_argument("--beta", type=float, default=0.0, help="dispersion coefficient (kdvb only)")
p.add_argument("--nu", type=float, default=0.1, help="viscosity; for nik, the control parameter r")
p.add_argument("--Lx", type=float, default=64.0)
p.add_argument("--nx", type=int, default=512)
p.add_argument("--save_nx", type=int, default=256)
p.add_argument("--dt", type=float, default=0.1, help="time between saved frames")
p.add_argument("--T", type=float, default=10.0)
p.add_argument("--h", type=float, default=0.00125, help="solver step")
p.add_argument("--ic", default="memno", choices=["memno", "grf", "random_fourier"])
p.add_argument("--ic_waves", type=int, default=20, help="memno IC: number of sine waves summed")
p.add_argument("--ic_kmax", type=int, default=8, help="memno IC: largest wavenumber (inclusive)")
p.add_argument("--grf_alpha", type=float, default=2.0)
p.add_argument("--grf_kmax", type=int, default=None)
p.add_argument("--warmup", type=float, default=0.0, help="discard this much initial time")
p.add_argument("--n_train", type=int, default=2048)
p.add_argument("--n_test", type=int, default=256)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default=None)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--batch", type=int, default=512)
args = p.parse_args()
torch.set_num_threads(args.threads)

name = args.name or f"{args.pde}_nu{args.nu:g}"
n_save = round(args.T / args.dt)
n_warm = round(args.warmup / args.dt)
gen = torch.Generator().manual_seed(args.seed)
B = args.n_train + args.n_test
if args.ic == "memno":
    u0 = ic_memno_ks(B, args.nx, args.Lx, gen, n_waves=args.ic_waves, kmax=args.ic_kmax)
elif args.ic == "random_fourier":
    u0 = ic_random_fourier(B, args.nx, args.Lx, gen)
else:
    u0 = ic_grf(B, args.nx, args.Lx, gen, alpha=args.grf_alpha, kmax=args.grf_kmax)

solver = ETDRK4(args.pde, args.nx, args.Lx, args.nu, args.h, beta=args.beta)
t0 = time.time()
chunks = []
for i in range(0, B, args.batch):  # batch to bound memory
    u = solver.evolve(u0[i:i + args.batch], args.dt, n_save + n_warm)[:, n_warm:]
    chunks.append(u[..., :: args.nx // args.save_nx].float())
    print(f"{name}: {i + len(chunks[-1])}/{B} trajectories, {time.time() - t0:.0f}s", flush=True)
u = torch.cat(chunks)
assert torch.isfinite(u).all()
meta = dict(vars(args), name=name, n_frames=n_save + 1, S=args.save_nx)
os.makedirs("data", exist_ok=True)
torch.save(dict(train=u[: args.n_train].clone(), test=u[args.n_train:].clone(), meta=meta), f"data/{name}.pt")
print(json.dumps(meta))
