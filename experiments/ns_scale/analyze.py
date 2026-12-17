"""Chunking at scale in 2D (Navier-Stokes, viscosity 1e-3 and 1e-5), from the saved metrics. For each grid, width and
chunk length: time-averaged and final rollout error, per-call error eps_c, gain over one-step, and the per-frame
rule eps_c / (c eps_1).

  python experiments/ns_scale/analyze.py"""
import json
import numpy as np

CS = (1, 2, 8)


def main():
    out = {}
    sign = sign_sqrt = n = 0
    for nu in ("1e-3", "1e-5"):
        for res in (64, 32):
            for h in (64, 32):
                rows = {}
                for c in CS:
                    m = json.load(open(f"runs/ns_memno_nu{nu}/r{res}_ffno2d_k1_c{c}_w{h}_s0/metrics.json"))
                    e = np.array(m["final_err_mean"])
                    rows[c] = dict(avg=float(e.mean()), end=float(e[-1]), eps=float(m["eps"][-1]), hours=m["train_time"] / 3600)
                one = rows[1]
                out[f"nu{nu}_r{res}_w{h}"] = rows
                print(f"\n== nu = {nu}, {res} x {res}, width {h}: one-step time-avg {one['avg']:.4f}, last frame "
                      f"{one['end']:.4f}, per-call {one['eps']:.4f}, last frame / per-call {one['end'] / one['eps']:.1f}")
                for c in CS[1:]:
                    r = rows[c]
                    ratio, rule = r["avg"] / one["avg"], r["eps"] / one["eps"] / c
                    n += 1; sign += (ratio < 1) == (rule < 1); sign_sqrt += (ratio < 1) == (rule * np.sqrt(c) < 1)
                    print(f"  {c} frames: error / one-step  time-avg {ratio:.2f} (gain {1 / ratio:.2f}x)  last frame "
                          f"{r['end'] / one['end']:.2f} | rule eps_c/(c eps_1) = {rule:.2f}  eps_c/eps_1 = {rule * c:.2f}")
    print(f"\nrule sign right: {sign} of {n}; with sqrt(c) in place of c: {sign_sqrt} of {n}")
    print(f"GPU hours: {sum(r['hours'] for rows in out.values() for r in rows.values()):.1f}")
    json.dump(out, open("experiments/ns_scale/results/width_grid.json", "w"), indent=1)
    print("saved experiments/ns_scale/results/width_grid.json")


if __name__ == "__main__":
    main()
