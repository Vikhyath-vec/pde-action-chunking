"""Where the 2D rollouts go wrong in wavenumber: energy of the predicted vorticity in wavenumbers 21-32 along the
rollout, its growth per model call, and whether the rollout diverged.

  python experiments/kolmogorov_2d/spectrum.py"""
import glob
import json
import numpy as np
import torch

LO, HI = 21, 32
K = np.fft.fftfreq(64, 1 / 64)
KK = np.sqrt(K[:, None] ** 2 + K[None] ** 2).round().astype(int)
MASK = (KK >= LO) & (KK <= HI)


def band(p):  # (B, F, H, W) -> (F,) mean band energy
    f = np.abs(np.fft.fft2(p.astype(np.float64))) ** 2 / 64 ** 4
    return f[..., MASK].sum(-1).mean(0)


def main():
    test = torch.load("data/kf40.pt")["test"][:8, 4:].numpy()   # rollouts start from frame t0 = 3
    truth = band(test)
    out = dict(truth_band=float(truth.mean()), groups={})
    print(f"truth: band {LO}-{HI} energy {truth.mean():.3g} (min {truth.min():.3g}, max {truth.max():.3g})")
    groups = [(a, b) for a in ("ffno", "unet") for b in ("b8k", "b32k")] + [("ffno", "m16b32k"), ("ffno", "nhib32k"), ("ffno", "nlob32k")]
    for arch, tag in groups:
        for c in (1, 2, 4, 8, 16):
            rows = []
            for rd in sorted(glob.glob(f"runs/kf40/r64_{arch}2d_k1_c{c}_{tag}_s*")):
                z = np.load(rd + "/eval.npz")
                with np.errstate(all="ignore"):
                    e = band(z["pred"])
                e = np.where(np.isfinite(e), e, 1e300)
                ends = e[c - 1::c]                              # band energy at the last frame of each call
                n = len(ends)
                over = np.where(ends > 100 * truth.mean())[0]
                m = int(over[0]) + 1 if len(over) else n
                g = float((ends[m - 1] / truth.mean()) ** (0.5 / m))   # amplitude growth per call
                err = np.median(z["err"], 0)
                rows.append(dict(run=rd, growth_per_call=g, calls_fit=m, band_end=float(e[-1]),
                                 diverged=bool(not np.isfinite(err[-1]) or err[-1] > 1.0)))
            if rows:
                out["groups"][f"{arch}_{tag}_c{c}"] = rows
                print(f"{arch} {tag} c={c:2d}: amplitude growth per call in band " +
                      " ".join(f"{r['growth_per_call']:.2f}" for r in rows) + " | band at end / truth " +
                      " ".join(f"{r['band_end'] / truth.mean():.3g}" for r in rows) +
                      f" | diverged {sum(r['diverged'] for r in rows)}/{len(rows)}")
    json.dump(out, open("experiments/kolmogorov_2d/results/spectrum.json", "w"), indent=1)
    print("saved experiments/kolmogorov_2d/results/spectrum.json")


if __name__ == "__main__":
    main()
