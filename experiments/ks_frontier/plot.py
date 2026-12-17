"""Pareto frontier of error vs compute (log-log) from ks_frontier/results/frontier_{1d,2d}.json.

  --metric native            each model scored against the truth on its own grid
  --metric band [--band 32]  prediction and truth band-limited to a common grid. Models within 1.5x of their grid's
                             aliasing floor are drawn hollow and kept off the frontier.
  --flow                     also plot the flow-map models from chunk_decoders/results/scores.json (1D only)
  --flow_all                 include the S4D and FiLM-on-all-layers flow variants

  python experiments/ks_frontier/plot.py --dim 1d --metric native"""
import argparse, json
import numpy as np

KEY = {"1d": "end", "2d": "avg"}
PRIMARY = {"1d": "32", "2d": "16"}


def load(dim, flow=False, flow_all=False):
    """Frontier models, plus (with flow) the flow-map models, tagged so the figure can tell them apart."""
    d = json.load(open(f"experiments/ks_frontier/results/frontier_{dim}.json"))
    floors = d.pop("_floors")
    for r in d.values():
        r["flow"] = False
    if flow:
        f = json.load(open("experiments/chunk_decoders/results/scores.json"))
        f.pop("_floors", None)
        for lab, r in f.items():
            if r["c"] == 1:  # per-frame memory baselines duplicate the c=1 models
                continue
            if not flow_all and (r["memory"] != "none" or r["mem_pos"] >= 0):
                continue
            d[lab] = r
    return floors, d


def frontier(pts):
    """pts: list of (cost, err, label). Pareto-minimal in both."""
    out, best = [], np.inf
    for cost, err, lab in sorted(pts):
        if err < best:
            out.append((cost, err, lab)); best = err
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", required=True, choices=("1d", "2d"))
    p.add_argument("--metric", default="band", choices=("band", "native"))
    p.add_argument("--band", default=None, help="band metric only; default is the primary band")
    p.add_argument("--flow", action="store_true", help="1D only: overlay the flow-map models (stars)")
    p.add_argument("--flow_all", action="store_true", help="with --flow: include the S4D and mem_pos-0 variants")
    a = p.parse_args()
    native = a.metric == "native"
    a.flow = a.flow or a.flow_all
    band = "native" if native else (a.band or PRIMARY[a.dim])
    k = KEY[a.dim]
    floors, cfgs = load(a.dim, a.flow or a.flow_all, a.flow_all)

    adm, excl = [], []
    for lab, r in cfgs.items():
        b = r["bands"].get(band)
        if b is None:
            continue
        (excl if b["floor_limited"] else adm).append((r["frame_ms"], b[k], lab))
    fr = frontier(adm)
    stat = "error at t=2.5" if a.dim == "1d" else "time-averaged error"
    print(f"\n=== {a.dim.upper()}, {'native grid' if native else 'band ' + band} ({stat}) ===")
    print(f"admissible {len(adm)}, floor-limited (excluded) {len(excl)}")
    if excl:
        print("  excluded: " + ", ".join(f"{l}({e:.4g} vs floor {floors[l.split('_')[0][1:] + '_' + band]:.4g})"
                                         for _, e, l in sorted(excl, key=lambda t: t[2])))
    print("\nPareto frontier, cheapest first:")
    for cost, err, lab in fr:
        print(f"  {lab:16s} {cost:9.3f} ms/frame   error {err:.5g}")
    chunked = [l for _, _, l in fr if cfgs[l]["c"] >= 2]
    print(f"\nfrontier points chunked (c >= 2): {len(chunked)} of {len(fr)}")
    if a.flow:
        nf = [l for _, _, l in fr if cfgs[l]["flow"]]
        print(f"frontier points that are flow maps: {len(nf)} of {len(fr)}" + (f"  ({', '.join(nf)})" if nf else ""))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    CAT = ["#2A6FDB", "#D1495B", "#2E8B57", "#E09F3E", "#6A4C93"]
    MARK = {64: "o", 128: "s", 256: "^"}
    grids = sorted({cfgs[l]["res"] for _, _, l in adm + excl})
    widths = sorted({cfgs[l]["width"] for _, _, l in adm + excl})
    col = {g: CAT[i % len(CAT)] for i, g in enumerate(grids)}
    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    errs = [e for _, e, _ in adm + excl]
    lo, hi = min(errs) / 1.8, max(errs) * 1.8

    # aliasing floor of each grid (skipped when far below every model on that grid)
    if not native:
        for g in grids:
            f = floors.get(f"{g}_{band}")
            if f is None or not np.isfinite(f) or not (lo < f < hi):
                continue
            ax.axhline(f, color=col[g], lw=1.0, ls=":", alpha=0.8, zorder=1)
            ax.annotate(f"{g}-point floor" if a.dim == "1d" else f"{g} x {g} floor",
                        (0.004, f), xycoords=("axes fraction", "data"), textcoords="offset points",
                        xytext=(0, 2.5), ha="left", va="bottom", fontsize=7, color=col[g],
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75))

    for g in grids:
        for w in widths:
            for pts, filled in ((adm, True), (excl, False)):
                for is_flow, mk, sz in ((False, MARK.get(w, "D"), 58), (True, "*", 170)):
                    sel = [(c, e) for c, e, l in pts if cfgs[l]["res"] == g and cfgs[l]["width"] == w
                           and cfgs[l]["flow"] == is_flow]
                    if not sel:
                        continue
                    ax.scatter([c for c, _ in sel], [e for _, e in sel], s=sz, marker=mk,
                               color=col[g] if filled else "white", edgecolor=col[g], linewidth=1.6, zorder=3)
    for c, e, l in adm + excl:
        f_ = cfgs[l]["flow"]
        ax.annotate((r"$\tau$=" if f_ else "c=") + str(cfgs[l]["c"]), (c, e), textcoords="offset points",
                    xytext=(0, -15 if f_ else 8), ha="center", fontsize=7.5,
                    color="#52514e", fontweight="bold" if f_ else "normal")
    if fr:
        ax.plot([c for c, _, _ in fr], [e for _, e, _ in fr], color="#0b0b0b", lw=1.4, ls="--", zorder=2)
    ax.set_ylim(lo, hi)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("model compute per simulated frame (ms, one CPU thread)")
    ax.set_ylabel(("error at $t=2.5$" if a.dim == "1d" else "time-averaged error") +
                  (", own grid" if native else f", common band {band}"))
    pde = "1D Kuramoto-Sivashinsky" if a.dim == "1d" else "2D Navier-Stokes, viscosity 1e-5"
    ax.set_title(f"{pde}: " + ("each model scored on its own grid" if native else
                 f"predictions and truth band-limited to {band}{'' if a.dim == '1d' else ' x ' + band}") +
                 "\n(point labels: frames per call" +
                 (";  circles/squares = one shared pass, stars = one pass per frame)" if a.flow else ")"),
                 fontsize=10)
    ax.grid(True, which="both", color="#e4e3df", lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    dot = lambda **kw: Line2D([], [], ls="none", ms=7.5, **kw)
    handles = [dot(marker="o", color=col[g], label=f"{g} points" if a.dim == "1d" else f"{g} x {g}") for g in grids]
    handles += [dot(marker=MARK.get(w, "D"), color="#8a8984", label=f"width {w}") for w in widths]
    if a.flow and any(cfgs[l]["flow"] for _, _, l in adm + excl):
        handles += [Line2D([], [], ls="none", marker="*", ms=13, color="#8a8984",
                           label="star: flow map\n(full pass per frame)")]
    handles += [Line2D([], [], color="#0b0b0b", lw=1.4, ls="--", label="Pareto frontier")]
    if excl:
        handles += [dot(marker="o", mfc="white", mec="#8a8984", mew=1.6, color="none",
                        label="hollow: at its grid's\naliasing floor, excluded")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(1.015, 1.0), borderaxespad=0)
    out = (f"experiments/ks_frontier/figures/frontier_{a.dim}_{'native' if native else 'band' + band}"
           f"{'_flowall' if a.flow_all else '_flow' if a.flow else ''}.png")
    fig.tight_layout(); fig.savefig(out, dpi=300)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
