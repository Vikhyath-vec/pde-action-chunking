"""Regenerate the first 32 test trajectories of a Navier-Stokes dataset on the full solver grid and check
that their 64 x 64 samples match the stored test data. Needed by the 2D carry law in experiments/chunk_law.

  python src/data/generate_ns2d_fine.py --nu 1e-3   ->  data/ns_memno_nu1e-3_fine.pt"""
import argparse, sys, time
import torch
sys.path[:0] = ["src", "experiments"]
from data.ns2d import NS2D, grf

SET = {"1e-3": dict(nu=1e-3, T=16.0, dt=0.5, n=256, h=1e-3), "1e-5": dict(nu=1e-5, T=3.2, dt=0.1, n=512, h=5e-4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nu", required=True, choices=list(SET))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n_traj", type=int, default=32)
    a = p.parse_args()
    s = SET[a.nu]
    dtype = torch.float64 if a.device == "cpu" else torch.float32
    nf, sub = round(s["T"] / s["dt"]), round(s["dt"] / s["h"])
    w0 = grf(64, s["n"], seed=1000 + 1024, amp=2 ** 0.5)[:a.n_traj]
    sol = NS2D(s["n"], nu=s["nu"], dt=s["h"], device=a.device, dtype=dtype)
    wh = torch.fft.rfft2(w0.to(dtype).to(a.device)) * sol.mask
    out, t0 = [w0.float()], time.time()
    for f in range(nf):
        for _ in range(sub):
            wh = sol.step(wh)
        out.append(torch.fft.irfft2(wh, s=(s["n"], s["n"])).float().cpu())
        if (f + 1) % 8 == 0:
            print(f"nu {a.nu}: frame {f + 1}/{nf}, {time.time() - t0:.0f}s", flush=True)
    fine = torch.stack(out, 1)
    saved = torch.load(f"data/ns_memno_nu{a.nu}.pt")["test"][:a.n_traj]
    st = s["n"] // 64
    rel = (fine[:, :, ::st, ::st] - saved).flatten(2).norm(dim=-1) / saved.flatten(2).norm(dim=-1)
    print(f"nu {a.nu}: 64 x 64 samples of the regenerated trajectories vs the saved test data, largest relative "
          f"difference over trajectories: frame 0 {rel[:, 0].max():.1e}, middle {rel[:, nf // 2].max():.1e}, last {rel[:, -1].max():.1e}", flush=True)
    torch.save(dict(fine=fine, match=rel, meta=dict(s, device=a.device, n_traj=a.n_traj)), f"data/ns_memno_nu{a.nu}_fine.pt")


if __name__ == "__main__":
    main()
