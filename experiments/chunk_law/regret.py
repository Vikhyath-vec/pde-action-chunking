"""How well does each rule choose the chunk length? Regret = measured error at the chosen c over the best measured
error, over every dataset and horizon in results/law.json.

  python experiments/chunk_law/regret.py [--seeds 0-2]"""
import glob, json, os, sys
import numpy as np
sys.path[:0] = ["src", "experiments"]
from eval.summarize import diverged
from error_growth_onset.analyze import crossing

PAT = "[0-2]" if "--seeds" in sys.argv else "[0-9]"


def eps_over_c(data, c):
    v = [float(np.load(f"{d}/eval.npz")["eps"][-1]) for d in sorted(glob.glob(f"runs/{data}/r64_k1_c{c}_s{PAT}"))
         if os.path.exists(f"{d}/eval.npz")]
    return np.mean(v) / c


def meas(data, c, N):
    v = []
    for d in sorted(glob.glob(f"runs/{data}/r64_k1_c{c}_s{PAT}")):
        if os.path.exists(f"{d}/eval.npz"):
            e = np.load(f"{d}/eval.npz")["err"]
            if not diverged(e) and N - 1 < e.shape[1]:
                v.append(np.median(e[:, N - 1]))
    return float(np.mean(v)) if v else np.nan


def main():
    law = json.load(open("experiments/chunk_law/results/law.json"))
    eg = json.load(open("experiments/error_dynamics/results/error_growth_long.json"))
    reg = {k: [] for k in ("law", "no_damping", "no_memory", "eps/c", "crossing", "one-step", "8 frames")}
    best_meas = []
    for data, byN in law.items():
        for N, row in byN.items():
            cs = [int(c) for c in row["cs"]]
            m = {c: meas(data, c, int(N)) for c in cs}
            cs = [c for c in cs if np.isfinite(m[c])]
            best = min(m[c] for c in cs)
            best_meas.append((data, N, min(cs, key=m.get)))
            for mode in ("law", "no_damping", "no_memory"):
                pick = min(cs, key=lambda c: row["raw"][str(c)][mode])
                reg[mode].append(m[pick] / best)
            reg["eps/c"].append(m[min(cs, key=lambda c: eps_over_c(data, c))] / best)
            x = crossing(eg[f"runs/{data}/r64_k1_c1_s0"]["growth_residual"])
            reg["crossing"].append(m[max(c for c in cs if x is None or c <= max(x, 1))] / best)
            reg["one-step"].append(m[1] / best)
            reg["8 frames"].append(m[8] / best)
    print(f"{len(best_meas)} dataset-horizon pairs (seeds {PAT})")
    for k, v in reg.items():
        v = np.array(v)
        print(f"  {k:12s} median {np.median(v):.3f}  mean {v.mean():.2f}  within 10% {100 * np.mean(v <= 1.1):.0f}%")
    print("  best measured c:", " ".join(f"{d}@{N}:{c}" for d, N, c in best_meas))


if __name__ == "__main__":
    main()
