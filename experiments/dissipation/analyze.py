"""How does the benefit of chunking change with dissipation? KdV-Burgers with viscosity from 0 to 0.1.
Prints error vs chunk length relative to one-step, divergence counts, one-step vs 8-frame error at several
horizons and the measured contraction of the true chunk map.

  python experiments/dissipation/analyze.py"""
import glob, json, os
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import diverged

NUS = ("0", "0.001", "0.003", "0.01", "0.03", "0.1")
CS = (1, 2, 4, 8, 16)
DT, T_READ = 0.1, (2.5, 4.5, 10.0, 19.0)


def runs(nu, c):
    return [d for d in sorted(glob.glob(f"runs/kdvb_nu{nu}/r64_k1_c{c}_s[0-9]")) if os.path.exists(f"{d}/eval.npz")]


def main():
    out = {}
    for nu in NUS:
        row = dict(err={}, div={}, partial={}, eps={}, seed_err={})
        for c in CS:
            errs, dv, part, eps = {t: [] for t in T_READ}, 0, [], []
            for d in runs(nu, c):
                z = np.load(f"{d}/eval.npz")
                e = z["err"]
                eps.append(float(z["eps"][-1]))
                part.append(float(((~np.isfinite(e)) | (e > 3)).any(1).mean()))
                if diverged(e):
                    dv += 1
                    continue
                for t in T_READ:
                    if round(t / DT) - 1 < e.shape[1]:
                        errs[t].append(float(np.median(e[:, round(t / DT) - 1])))
            n = len(eps)
            if not n:
                continue
            row["err"][c] = {str(t): (np.mean(v), np.std(v), len(v)) for t, v in errs.items() if v}
            row["seed_err"][c] = {str(t): v for t, v in errs.items() if v}
            row["div"][c] = (dv, n)
            row["partial"][c] = part
            row["eps"][c] = float(np.mean(eps))
        if not row["eps"]:
            continue
        cs = sorted(row["eps"])
        ts = [str(t) for t in T_READ if str(t) in row["err"].get(1, {})]
        ref = "10.0" if "10.0" in ts else ts[-1]
        row["ref_time"] = ref
        row["argmin_eps_over_c"] = min(cs, key=lambda c: row["eps"][c] / c)
        for t in ts:
            ok = [c for c in cs if t in row["err"][c]]
            row.setdefault("best_c", {})[t] = min(ok, key=lambda c: row["err"][c][t][0])
        if 1 in row["err"] and 8 in row["err"]:
            for t in ts:
                a, b = row["seed_err"][1][t], row["seed_err"][8][t]
                row.setdefault("c8_vs_c1", {})[t] = dict(ratio=np.median(b) / np.median(a), p=mannwhitneyu(b, a).pvalue,
                                                         n1=len(a), n8=len(b))
        cf = f"experiments/error_dynamics/results/contraction/kdvb_nu{nu}.json"
        if os.path.exists(cf):
            cd = json.load(open(cf))
            row["contraction"] = {k: dict(log_kappa=cd["log_kappa"][k]["median"], n_expanding=cd["n_expanding"][k]["median"])
                                  for k in cd["log_kappa"]}
        out[nu] = row
        print(f"\nnu = {nu}  (relative errors read at t = {ref})")
        for c in cs:
            e1 = row["err"][1][ref][0] if 1 in row["err"] else None
            ec = row["err"][c].get(ref, (None, None, 0))
            rel = f"{ec[0] / e1:.2f}x one-step" if (e1 and ec[0]) else "n/a"
            print(f"  c={c:2d}: diverged {row['div'][c][0]}/{row['div'][c][1]}  max partial {max(row['partial'][c]):.2f}  "
                  f"err {ec[0] if ec[0] is None else round(ec[0], 4)} ({rel}, n={ec[2]})  eps_c {row['eps'][c]:.2e}")
        print(f"  argmin eps_c/c = {row['argmin_eps_over_c']}; best c by error at each horizon: {row.get('best_c')}")
        for t, v in row.get("c8_vs_c1", {}).items():
            print(f"  t={t}: 8-frame / one-step median error {v["ratio"]:.2f} (seeds {v['n8']} / {v['n1']}, Mann-Whitney p = {v['p']:.2g})")
        if 1 in row["div"] and 8 in row["div"]:
            a, b = row["div"][1], row["div"][8]
            p = fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]], alternative="greater").pvalue
            print(f"  divergence one-step {a[0]}/{a[1]} vs 8-frame {b[0]}/{b[1]}: one-sided Fisher p = {p:.3g}")
        if "contraction" in row:
            print("  true chunk map: " + "  ".join(f"{k} fr: logk {v['log_kappa']:+.3f}, {v['n_expanding']:.0f} exp"
                                                    for k, v in row["contraction"].items()))
    json.dump(out, open("experiments/dissipation/results/kdvb.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
