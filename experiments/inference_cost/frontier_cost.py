"""Cost of every checkpoint of the 1D and 2D resolution ladders, paired with their stored errors.
Cost = seconds of model compute per simulated frame, on CPU (1 thread) and batched on the local GPU.

  python experiments/inference_cost/frontier_cost.py"""
import json
import sys
import time
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from eval.utils2d import load as load2d


def seconds(m, x, dev):
    m, x = m.to(dev), x.to(dev)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    ts = []
    with torch.no_grad():
        for i in range(18):
            sync(); t = time.perf_counter(); m(x); sync()
            if i >= 3:
                ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def timing(m, shape):
    torch.set_num_threads(1)
    cpu1 = seconds(m, torch.randn(1, 1, *shape), "cpu")
    batch = seconds(m, torch.randn(64, 1, *shape), "mps") / 64
    return cpu1, batch


def main():
    out = {"1d": {}, "2d": {}}
    ladder = json.load(open("experiments/ks_scale/results/ladder.json"))
    for res in (32, 48, 64, 96, 128):
        pat = "runs/ks_memno_nu0.1/r{res}_k1_c{c}_w128_s0" if res in (32, 128) else "runs/ks_memno_nu0.1_s384/r{res}_k1_c{c}_w128_s0"
        print(f"\n== 1D, {res} points: frames per call | error at t=2.5 (x one-step) | ms per frame, CPU one thread (x one-step) | batched GPU", flush=True)
        for c in (1, 2, 4, 8):
            m, _ = load_run(pat.format(res=res, c=c), "cpu")
            cpu1, batch = timing(m, (res,))
            err = float(np.mean([r["end"] for r in ladder[str(res)][str(c)]]))
            out["1d"][f"r{res}_c{c}"] = dict(err=err, call_cpu1=cpu1, call_batch=batch, frame_cpu1=cpu1 / c, frame_batch=batch / c)
            o = out["1d"][f"r{res}_c1"]
            print(f"  {c} | {err:.4g} ({err / o['err']:.2f}) | {1e3 * cpu1 / c:.3f} ({cpu1 / c / o['frame_cpu1']:.2f}) | "
                  f"{1e6 * batch / c:.1f} us ({batch / c / o['frame_batch']:.2f})", flush=True)
    width_grid = json.load(open("experiments/ns_scale/results/width_grid.json"))
    for res, name in ((16, "r16"), (24, "r24_fourier"), (32, "r32"), (64, "r64")):
        print(f"\n== 2D, nu 1e-5, {res} x {res}: frames per call | time-averaged error (x one-step) | ms per frame, CPU one thread (x one-step) | batched GPU", flush=True)
        for c in (1, 2, 8):
            rd = f"runs/ns_memno_nu1e-5/{name}_ffno2d_k1_c{c}_w64_s0"
            err = float(np.mean(json.load(open(rd + "/metrics.json"))["final_err_mean"])) if res < 32 else width_grid[f"nu1e-5_r{res}_w64"][str(c)]["avg"]
            cpu1, batch = timing(load2d(rd), (res, res))
            out["2d"][f"r{res}_c{c}"] = dict(err=err, call_cpu1=cpu1, call_batch=batch, frame_cpu1=cpu1 / c, frame_batch=batch / c)
            o = out["2d"][f"r{res}_c1"]
            print(f"  {c} | {err:.4g} ({err / o['err']:.2f}) | {1e3 * cpu1 / c:.3f} ({cpu1 / c / o['frame_cpu1']:.2f}) | "
                  f"{1e6 * batch / c:.1f} us ({batch / c / o['frame_batch']:.2f})", flush=True)
    json.dump(out, open("experiments/inference_cost/results/frontier_cost.json", "w"), indent=1)
    plot(out)


def plot(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.summarize import CAT, INK, INK2, style
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5})
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
    panels = (("1d", (32, 48, 64, 96, 128), (1, 2, 4, 8), "1D Kuramoto-Sivashinsky", "{} points", "error at t = 2.5"),
              ("2d", (16, 24, 32, 64), (1, 2, 8), "2D Navier-Stokes, viscosity 1e-5", "{0} x {0}", "time-averaged error"))
    for ax, (dim, grids, cs, title, lab, ylab) in zip(axs, panels):
        for i, res in enumerate(grids):
            rows = [out[dim][f"r{res}_c{c}"] for c in cs]
            x, y = [1e3 * r["frame_cpu1"] for r in rows], [r["err"] for r in rows]
            ax.plot(x, y, color=CAT[i % len(CAT)], lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1, label=lab.format(res))
            for c, xi, yi in zip(cs, x, y):
                ax.annotate(str(c), (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=INK2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("model compute per simulated frame (ms, one CPU thread)"); ax.set_ylabel(ylab)
        ax.set_title(title + " (numbers: frames per call)", color=INK); style(ax); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("experiments/inference_cost/figures/frontier_cost.png", dpi=300); plt.close(fig)
    print("saved experiments/inference_cost/figures/frontier_cost.png")


if __name__ == "__main__":
    main()
