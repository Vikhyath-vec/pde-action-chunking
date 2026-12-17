"""One-step vs 8-frame models on KdV-Burgers: viscosity 0.1 at full resolution (10 seeds), and the viscosity sweep
observed on 16 of 64 points (5 seeds).

  python experiments/dissipation/analyze_res16.py"""
import glob, os
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import diverged

DT = 0.1


def summarize(nu, res, ts):
    out = {}
    for c in (1, 8):
        errs, dv, part = {t: [] for t in ts}, 0, []
        ds = [d for d in sorted(glob.glob(f"runs/kdvb_nu{nu}/r{res}_k1_c{c}_s[0-9]")) if os.path.exists(f"{d}/eval.npz")]
        for d in ds:
            e = np.load(f"{d}/eval.npz")["err"]
            part.append(float(((~np.isfinite(e)) | (e > 3)).any(1).mean()))
            if diverged(e):
                dv += 1
                continue
            for t in ts:
                errs[t].append(float(np.median(e[:, round(t / DT) - 1])))
        out[c] = dict(n=len(ds), div=dv, partial=part, errs=errs)
    return out


def show(label, nu, res, ts):
    o = summarize(nu, res, ts)
    if not o[1]["n"] or not o[8]["n"]:
        return
    a, b = o[1], o[8]
    p = fisher_exact([[a["div"], a["n"] - a["div"]], [b["div"], b["n"] - b["div"]]], alternative="greater").pvalue
    print(f"{label}: diverged one-step {a['div']}/{a['n']} vs 8-frame {b['div']}/{b['n']} (Fisher p = {p:.2g}); "
          f"rollouts blowing up per model: one-step {[round(x, 2) for x in a['partial']]}, 8-frame {[round(x, 2) for x in b['partial']]}")
    for t in ts:
        x, y = a["errs"][t], b["errs"][t]
        if x and y:
            pm = mannwhitneyu(y, x).pvalue if len(x) > 1 and len(y) > 1 else float("nan")
            print(f"    t={t}: one-step {np.median(x):.4f} (n={len(x)}), 8-frame {np.median(y):.4f} (n={len(y)}), "
                  f"ratio {np.median(y) / np.median(x):.2f}, Mann-Whitney p = {pm:.2g}")


def main():
    print("nu = 0.1, full resolution")
    show("  nu=0.1 res 64", "0.1", 64, (2.5, 4.5))
    print("viscosity sweep at 16 of 64 points")
    for nu in ("0", "0.003", "0.03"):
        show(f"  nu={nu} res 16", nu, 16, (2.5, 4.5, 10.0, 19.0))


if __name__ == "__main__":
    main()
