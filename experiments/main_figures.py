"""Main figures, written to figures/:

  frontier_1d.png         compute-error frontier in 1D (KS)
  decoders.png            chunk decoders against the linear head
  frontier_2d.png         compute-error frontier in 2D (Navier-Stokes)
  tail_2d.png             per-trajectory error at 64 x 64
  decoder_schematic.png   the three chunk decoders

Reads chunk_decoders/results/scores.json, ks_frontier/results/frontier_2d.json and ns_scale/results/tail_64.json.
Metric: native-grid error at t = 2.5 (1D) or time-averaged (2D), median over test trajectories, mean over seeds.
Cost: seconds per model call / c at batch 1 on one CPU thread.

  python experiments/main_figures.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "figures"
# Okabe-Ito palette, colour-blind safe
SER = ["#1F68BC", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]
CAT = dict(zip((32, 48, 64, 96, 128), SER))                      # grid resolution
OK, WARN = SER[2], SER[1]                                        # supervised / never supervised
MARK = {64: "o", 128: "s", 256: "^"}
GREY, INK, GRID = "#8A8984", "#1A1A1A", "#E6E5E2"
err = lambda v: v["bands"]["native"]["end"]
seeds = lambda v: v["bands"]["native"]["end_seeds"]


def kind(lab):
    """Which decoder / pipeline a label in experiments/chunk_decoders/results/scores.json belongs to."""
    if "_flow" in lab:
        return "flow"
    if "_refine" in lab:
        return "coupled"
    if "_mem1_" in lab:
        return "perframe"
    if "_frames26" in lab:
        return "frames26"
    return "chunk"  # linear-head chunk decoder


def load():
    scores = {k: v for k, v in json.load(open("experiments/chunk_decoders/results/scores.json")).items() if not k.startswith("_")}
    for k, v in scores.items():
        v["kind"] = kind(k)
    return scores


def pareto(pts):
    out, best = [], np.inf
    for c, e, l in sorted(pts):
        if e < best:
            out.append((c, e, l)); best = e
    return out


def finish(ax, xl, yl, title, log=("x", "y")):
    if "x" in log:
        ax.set_xscale("log")
    if "y" in log:
        ax.set_yscale("log")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# 1D frontier
def fig_frontier(scores):
    """Compute-error frontier, one panel per trunk width. Width 256 has a single model and is left out."""
    sel = {k: v for k, v in scores.items() if v["kind"] in ("chunk", "perframe") and v["memory"] == "none"}
    pts = [(v["frame_ms"], err(v), k) for k, v in sel.items()]
    fr = pareto(pts)
    widths = [64, 128]
    fig, axes = plt.subplots(1, len(widths), figsize=(7.4, 3.3), sharey=True)
    for ax, w in zip(axes, widths):
        sub = {k: v for k, v in sel.items() if v["width"] == w}
        for g in sorted({v["res"] for v in sub.values()}):
            for one in (False, True):  # c = 1 drawn hollow
                s_ = [(v["frame_ms"], err(v)) for v in sub.values()
                      if v["res"] == g and (v["c"] == 1) == one]
                if s_:
                    ax.scatter(*zip(*s_), s=62, marker="o", zorder=3, linewidths=1.6,
                               facecolors="none" if one else CAT[g], edgecolors=CAT[g])
        for c_, e_, l_ in [(c, e, l) for c, e, l in pts if sel[l]["width"] == w]:
            ax.annotate(f"c={sel[l_]['c']}", (c_, e_), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8, color=GREY)
        ax.plot([c for c, _, _ in fr], [e for _, e, _ in fr], color=INK, lw=1.2, ls="--", zorder=2,
                alpha=0.75)
        finish(ax, "compute per simulated frame (ms)", "error at $t=2.5$" if w == widths[0] else "",
               f"trunk width {w}")
        ax.grid(False, which="minor")
        ax.annotate("better", xy=(0.06, 0.08), xytext=(0.30, 0.30), xycoords="axes fraction",
                    textcoords="axes fraction", fontsize=8.5, color=GREY, ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.1))
    h = [Line2D([], [], ls="none", ms=7.5, marker="o", color=CAT[g], label=f"{g} points")
         for g in sorted({v["res"] for v in sel.values()})]
    h += [Line2D([], [], ls="none", ms=7.5, marker="o", mfc="none", mec=GREY, label="one-step ($c=1$)"),
          Line2D([], [], color=INK, lw=1.3, ls="--", label="Pareto frontier")]
    fig.legend(handles=h, frameon=False, fontsize=8.5, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.10), columnspacing=1.4, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/frontier_1d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fr, sel


# decoders
def fig_decoders(scores):
    """Each decoder's error as a ratio to the linear head it replaces (below 1 = better)."""
    rows = [("128 pt, $c$=8, w64", "r128_linear8_none_w64", "r128_flow8_none_w64",
             "r128_refine8_none2_none_w64", "r128_refine8_conv2_none_w64", "r128_refine8_attn2_none_w64"),
            ("128 pt, $c$=8, w128", "r128_linear8_none_w128", "r128_flow8_none_w128",
             "r128_refine8_none2_none_w128", "r128_refine8_conv2_none_w128", None),
            ("128 pt, $c$=4, w128", "r128_linear4_none_w128", "r128_flow4_none_w128",
             "r128_refine4_none2_none_w128", "r128_refine4_conv2_none_w128", None),
            ("48 pt, $c$=8, memory, w128", "r48_linear8_s4d_w128", "r48_flow8_s4d_w128",
             "r48_refine8_none2_s4d_w128", "r48_refine8_conv2_s4d_w128", None)]
    names = ["flow map", "refined, no mixing", "refined, conv mixing", "refined, attention"]
    off = np.linspace(-0.27, 0.27, len(names))
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.axhline(1.0, color=INK, lw=1.2, zorder=3)
    ax.axhspan(1.0, 3.0, color=GRID, alpha=0.55, zorder=0)
    for x, (title, base, *keys) in enumerate(rows):
        b0 = err(scores[base])
        for i, k in enumerate(keys):
            if k is None or k not in scores:
                continue
            v = scores[k]
            ax.scatter([x + off[i]] * len(seeds(v)), [e / b0 for e in seeds(v)], s=11, color=GREY,
                       zorder=4, linewidths=0)
            ax.scatter(x + off[i], err(v) / b0, s=62, color=SER[i], zorder=5, edgecolors="white", linewidths=1.0,
                       label=names[i] if x == 0 else None)
    ax.text(-0.42, 1.0, "linear head", fontsize=8, color=INK, va="bottom", ha="left")
    ax.text(-0.42, 2.55, "worse", fontsize=8, color=GREY, va="center", ha="left")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylabel("error / linear head")
    ax.set_yscale("log"); ax.set_ylim(0.55, 3.0)
    ax.set_yticks([0.6, 0.8, 1.0, 1.5, 2.0, 3.0]); ax.set_yticklabels(["0.6", "0.8", "1", "1.5", "2", "3"])
    ax.set_xlim(-0.45, len(rows) - 0.55)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.21),
              handletextpad=0.2, columnspacing=1.0)
    ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/decoders.png", dpi=300, bbox_inches="tight"); plt.close(fig)


# 2D frontier
def fig_2d():
    """2D compute-error frontier, one panel per trunk width. The frontier is over every model."""
    d = {k: v for k, v in json.load(open("experiments/ks_frontier/results/frontier_2d.json")).items() if not k.startswith("_")}
    # avg_tmed: median over trajectories of each trajectory's time-averaged error
    E = lambda v: v["bands"]["native"]["avg_tmed"]
    pts = [(v["frame_ms"], E(v), k) for k, v in d.items()]
    fr = pareto(pts)
    C2 = dict(zip((16, 24, 32, 64), SER))
    widths = sorted({v["width"] for v in d.values()})
    fig, axes = plt.subplots(1, len(widths), figsize=(7.4, 3.3), sharey=True)
    for ax, w in zip(axes, widths):
        sub = {k: v for k, v in d.items() if v["width"] == w}
        for g in sorted({v["res"] for v in sub.values()}):
            for one in (False, True):                       # hollow = scored from a single seed
                pt = [(v["frame_ms"], E(v)) for v in sub.values()
                      if v["res"] == g and (v["seeds"] == 1) == one]
                if pt:
                    ax.scatter(*zip(*pt), s=62, marker="o", zorder=3, linewidths=1.6,
                               facecolors="none" if one else C2[g], edgecolors=C2[g])
        for c_, e_, l_ in [(c, e, l) for c, e, l in pts if d[l]["width"] == w]:
            ax.annotate(f"c={d[l_]['c']}", (c_, e_), textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=8, color=GREY)
        ax.plot([c for c, _, _ in fr], [e for _, e, _ in fr], color=INK, lw=1.2, ls="--", zorder=2, alpha=0.75)
        finish(ax, "compute per simulated frame (ms)",
               "time-averaged error, own grid" if w == widths[0] else "", f"trunk width {w}")
        ax.grid(False, which="minor")
    h = [Line2D([], [], ls="none", ms=7.5, marker="o", color=C2[g], label=f"${g}^2$")
         for g in sorted({v["res"] for v in d.values()})]
    h += [Line2D([], [], ls="none", ms=7.5, marker="o", mfc="none", mec=GREY, label="one seed only"),
          Line2D([], [], color=INK, lw=1.2, ls="--", label="Pareto frontier")]
    fig.legend(handles=h, frameon=False, fontsize=8.5, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.10), columnspacing=1.4, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/frontier_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fr


# 2D per-trajectory tail
def fig_2d_tail():
    """Per-trajectory error at 64 x 64: the chunked model has a lower median but a heavier tail, so the mean and
    median over trajectories disagree on which model is better."""
    import glob
    def traj_err(pat, key):
        """Per-trajectory errors, from ns_scale/results/tail_64.json or from the runs' eval.npz if present."""
        cached = "experiments/ns_scale/results/tail_64.json"
        if os.path.exists(cached):
            return np.array(json.load(open(cached))[key])
        for rd in sorted(glob.glob("runs/ns_memno_nu1e-5/" + pat)):
            f = os.path.join(rd, "eval.npz")
            if os.path.exists(f):
                z = np.load(f)
                k = [k for k in z.files if z[k].ndim == 2]
                if k:
                    return np.sort(z[k[0]].mean(1))[::-1]
        return None
    arms = [("one-step (c=1)", traj_err("r64_ffno2d_k1_c1_w64_s0", "c1"), SER[0]),
            ("8-frame chunk (c=8)", traj_err("r64_ffno2d_k1_c8_w64_s0", "c8"), SER[1])]
    if any(a[1] is None for a in arms):
        print("tail_2d skipped: 2D eval.npz not found")
        return
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    n = len(arms[0][1])
    rank = np.arange(1, n + 1) / n * 100
    for lab, e, c_ in arms:
        ax.plot(rank, e, lw=1.8, color=c_, label=lab)
        ax.scatter([50], [np.median(e)], s=46, color=c_, zorder=4, edgecolors="white", linewidths=1.2)
    for lab, e, c_ in arms:
        ax.annotate(f"median {np.median(e):.4f}", (50, np.median(e)), textcoords="offset points",
                    xytext=(9, -16 if "8-frame" in lab else 8), fontsize=9, color=GREY)
    finish(ax, "test trajectories, ranked worst to best (%)", "error of that trajectory, time-averaged", "",
           log=("y",))
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/tail_2d.png", dpi=300); plt.close(fig)
    for lab, e, _ in arms:
        print(f"  {lab:22s} median {np.median(e):.5f}  mean {e.mean():.5f}  mean/median {e.mean()/np.median(e):.3f}  "
              f"p99 {np.percentile(e,99):.5f}  top5 share {e[:5].sum()/e.sum()*100:.1f}%")


# decoder schematic
def fig_decoder_schematic():
    """Schematic of the three chunk decoders."""
    from matplotlib.patches import Rectangle, FancyArrowPatch
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.25))
    C_TRUNK, C_HEAD, C_ARROW = SER[0], SER[2], GREY

    def trunk(ax, x0, label="shared trunk"):
        ax.add_patch(Rectangle((x0, 0.30), 0.13, 0.42, facecolor=C_TRUNK, alpha=0.85, lw=0))
        ax.text(x0 + 0.065, 0.51, label, rotation=90, ha="center", va="center",
                fontsize=8, color="white")

    def frames(ax, x0, n=4, lab=None, color=C_HEAD):
        ys = np.linspace(0.78, 0.22, n)
        for y in ys:
            ax.add_patch(Rectangle((x0, y - 0.055), 0.115, 0.11, facecolor=color, alpha=0.85, lw=0))
        if lab:
            ax.text(x0 + 0.0575, 0.06, lab, ha="center", va="center", fontsize=8, color=INK)
        return ys

    def arrow(ax, x1, y1, x2, y2, **kw):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                     lw=0.9, color=kw.pop("color", C_ARROW), **kw))

    # (a) linear head
    ax = axes[0]
    ax.text(0.03, 0.51, "$u_n$", fontsize=9.5, ha="center", va="center")
    arrow(ax, 0.07, 0.51, 0.17, 0.51)
    trunk(ax, 0.18)
    ys = frames(ax, 0.52, 4, "$c$ independent reads")
    for y in ys:
        arrow(ax, 0.32, 0.51, 0.51, y)
    ax.set_title("(a) linear head", fontsize=9.5)

    # (b) flow map
    ax = axes[1]
    ax.text(0.03, 0.51, "$u_n$", fontsize=9.5, ha="center", va="center")
    arrow(ax, 0.07, 0.51, 0.13, 0.51)
    ax.add_patch(Rectangle((0.14, 0.30), 0.09, 0.42, facecolor=C_TRUNK, alpha=0.85, lw=0))
    ax.text(0.185, 0.51, "first half", rotation=90, ha="center", va="center", fontsize=7.5, color="white")
    ys = np.linspace(0.78, 0.22, 4)
    for y in ys:
        ax.add_patch(Rectangle((0.33, y - 0.055), 0.14, 0.11, facecolor=C_TRUNK, alpha=0.55, lw=0))
        arrow(ax, 0.24, 0.51, 0.32, y)
        arrow(ax, 0.48, y, 0.55, y)
    ax.text(0.40, 0.06, "second half, once per frame", ha="center", va="center", fontsize=8, color=INK)
    frames(ax, 0.56, 4)
    ax.set_title("(b) flow map", fontsize=9.5)

    # (c) coupled chunk
    ax = axes[2]
    ax.text(0.03, 0.51, "$u_n$", fontsize=9.5, ha="center", va="center")
    arrow(ax, 0.07, 0.51, 0.15, 0.51)
    trunk(ax, 0.16)
    ys = frames(ax, 0.40, 4)
    for y in ys:
        arrow(ax, 0.30, 0.51, 0.39, y)
    ax.add_patch(Rectangle((0.585, 0.16), 0.115, 0.70, facecolor=SER[3], alpha=0.30, lw=0))
    ax.text(0.6425, 0.51, "mix along $c$", rotation=90, ha="center", va="center", fontsize=8, color=INK)
    for y in ys:
        arrow(ax, 0.52, y, 0.58, y)
        arrow(ax, 0.705, y, 0.765, y)
    frames(ax, 0.775, 4)
    ax.text(0.65, 0.06, "$K$ refinement rounds", ha="center", va="center", fontsize=8, color=INK)
    ax.set_title("(c) coupled chunk", fontsize=9.5)

    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT}/decoder_schematic.png", dpi=300)
    plt.close(fig)


FIGURES = ("frontier_1d", "decoders", "frontier_2d", "tail_2d", "decoder_schematic")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scores = load()
    fr, sel = fig_frontier(scores)
    print("1D frontier (plain chunk + one-step, matched pipeline):")
    for c, e, l in fr:
        print(f"  {l:26s} {c:8.3f} ms/frame  {e:.5g}  c={sel[l]['c']}")
    fig_decoders(scores)
    fig_decoder_schematic()
    fr2 = fig_2d()
    print("\n2D frontier:")
    for c, e, l in fr2:
        print(f"  {l:26s} {c:8.3f} ms/frame  {e:.5g}")
    print("\n2D per-trajectory tail at 64x64:")
    fig_2d_tail()
    missing = [f for f in FIGURES if not os.path.exists(f"{OUT}/{f}.png")]
    assert not missing, f"figures not built: {missing}"
    print(f"\nsaved {len(FIGURES)} figures to {OUT}/")
