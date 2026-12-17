"""How much chunking buys as the grid gets finer, in 1D and 2D. Gain = err(c = 1) / err(c) on the native grid, with
architecture, width, dataset and recipe fixed. The 1D grids 48-96 (ladder runs, 384-point data) and 32 / 128
(width-grid runs, 256-point data) use different test sets, so they are drawn as separate series. Uncertainty is
the per-seed relative spread of the two models added in quadrature.

  python experiments/ks_frontier/resolution_gain.py"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["src", "experiments"]
from main_figures import SER, GREY, INK, GRID

matplotlib.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                            "ytick.labelsize": 7.5, "legend.fontsize": 6.5})
OUT = "experiments/ks_frontier/figures"
CS = (2, 4, 8)
LADDERS = [("1D, KS, width 128", "experiments/ks_frontier/results/frontier_1d.json", 128, "Grid points",
            [("ks_memno_nu0.1_s384, ladder", (48, 64, 96), True),
             ("ks_memno_nu0.1, width-grid", (32, 128), False)]),
           ("2D, Navier-Stokes, width 64", "experiments/ks_frontier/results/frontier_2d.json", 64, "Grid points per side",
            [("ns_memno_nu1e-5", (16, 24, 32, 64), True)])]


def cell(d, res, c, w):
    k = f"r{res}_c{c}_w{w}"
    if k not in d:
        return None
    b = d[k]["bands"]["native"]
    s = b.get("end_seeds")
    rel = float(np.std(s, ddof=1) / np.mean(s)) if s and len(s) > 1 else None
    return b["end"], rel, d[k]["seeds"]


def gains(d, grids, w, c, store):
    xs, ys, es = [], [], []
    for res in grids:
        base, top = cell(d, res, 1, w), cell(d, res, c, w)
        if base is None or top is None:
            continue
        g = base[0] / top[0]
        rel = None if base[1] is None or top[1] is None else float(np.hypot(base[1], top[1]))
        store[f"r{res}_c{c}"] = dict(gain=g, rel_sd=rel, err_c1=base[0], err_c=top[0],
                                     seeds_c1=base[2], seeds_c=top[2])
        if rel is None:                        # single-seed cell, kept in the table and left off the figure
            continue
        xs.append(res); ys.append(g); es.append(g * rel)
    return xs, ys, es


os.makedirs(OUT, exist_ok=True)
out = {}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
for ax, (title, path, w, xl, groups) in zip(axes, LADDERS):
    d = json.load(open(path))
    ticks = sorted({g for _, gs, _ in groups for g in gs})
    for c, col in zip(CS, SER):
        for name, grids, joined in groups:
            out.setdefault(f"{title} | {name}", {})
            xs, ys, es = gains(d, grids, w, c, out[f"{title} | {name}"])
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=es, color=col, marker="o", markersize=4, capsize=2.5, elinewidth=1.0,
                        linewidth=2.0 if joined else 0.0, linestyle="-" if joined else "none",
                        markerfacecolor=col if joined else "white", markeredgecolor=col, markeredgewidth=1.4,
                        label=f"c = {c}" if joined else None)
    ax.axhline(1.0, color=GREY, linewidth=1.0, linestyle="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ticks); ax.set_xticklabels([str(g) for g in ticks])
    ax.set_yticks([0.5, 1, 2]); ax.set_yticklabels(["0.5", "1", "2"]); ax.set_ylim(0.38, 2.2)
    ax.minorticks_off()
    ax.set_xlabel(xl); ax.set_title(title, fontsize=8, color=INK)
    ax.grid(True, which="major", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=GREY, labelcolor=INK)
axes[0].set_ylabel("Error at c = 1 over error at c")
axes[0].legend(frameon=False, loc="lower left", labelcolor=INK)
axes[0].text(0.03, 0.30, "hollow, second dataset. single-seed cells omitted", transform=axes[0].transAxes, fontsize=6.5, color=GREY)
fig.tight_layout()
fig.savefig(f"{OUT}/resolution_gain.png", dpi=300)

for title in out:
    if not out[title]:
        continue
    print(f"\n== {title}")
    for res in sorted({int(k.split("_")[0][1:]) for k in out[title]}):
        row = []
        for c in CS:
            k = f"r{res}_c{c}"
            if k not in out[title]:
                row.append("c%d      --      " % c); continue
            g, r = out[title][k]["gain"], out[title][k]["rel_sd"]
            row.append(f"c{c} {g:5.2f} +/- {g * r:4.2f}" if r is not None else f"c{c} {g:5.2f}  1 seed ")
        best = max((c for c in CS if f"r{res}_c{c}" in out[title]), key=lambda c: out[title][f"r{res}_c{c}"]["gain"])
        print(f"  {res:4d}   " + "   ".join(row) + f"   best c = {best}")

# Scale check: 2D has widths 32 and 64 at 32^2 and 64^2.
d2 = json.load(open("experiments/ks_frontier/results/frontier_2d.json"))
scale = {}
print("\n== 2D scale check, gain at width 32 against width 64 (n = seeds behind the gain)")
for res in (32, 64):
    row = []
    for c in CS:
        g, n = {}, {}
        for w in (32, 64):
            base, top = cell(d2, res, 1, w), cell(d2, res, c, w)
            if base and top:
                g[w] = base[0] / top[0]; n[w] = min(base[2], top[2])
        if len(g) == 2:
            scale[f"r{res}_c{c}"] = dict(gain_w32=g[32], gain_w64=g[64], ratio=g[32] / g[64],
                                         seeds_w32=n[32], seeds_w64=n[64])
            row.append(f"c{c} w32 {g[32]:5.2f} (n={n[32]})  w64 {g[64]:5.2f} (n={n[64]})")
        else:
            row.append(f"c{c}   --")
    print(f"  {res}^2   " + "   ".join(row))
out["2D scale check"] = scale
json.dump(out, open("experiments/ks_frontier/results/resolution_gain.json", "w"), indent=1)
print(f"\nwrote {OUT}/resolution_gain.png and experiments/ks_frontier/results/resolution_gain.json")
