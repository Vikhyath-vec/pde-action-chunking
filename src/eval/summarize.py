"""Shared helpers for loading runs, grouping seeds and plotting, plus a CLI that summarizes a group of runs.

  python src/eval/summarize.py ks22 --filter "k1_" --out experiments/chunk_length/figures/ks22.png"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# blue ramp for ordered chunk sizes
SEQ = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b", "#0a2a52"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def diverged(err, thresh=3.0, frac=0.5):
    """True if at least `frac` of the test rollouts reach nRMSE > thresh (or non-finite). err: (n_traj, T)."""
    return bool(((~np.isfinite(err)) | (err > thresh)).any(1).mean() >= frac)


def load_runs(data, filt=""):
    runs = []
    for d in sorted(glob.glob(f"runs/{data}/*/")):
        if filt and not all(f in d for f in filt.split(",")):
            continue
        if not os.path.exists(f"{d}metrics.json"):
            continue
        cfg = json.load(open(f"{d}config.json"))
        met = json.load(open(f"{d}metrics.json"))
        ev = np.load(f"{d}eval.npz")
        dyn = json.load(open(f"{d}dynamics.json")) if os.path.exists(f"{d}dynamics.json") else None
        runs.append(dict(dir=d, cfg=cfg, met=met, err=ev["err"], eps=ev["eps"], dyn=dyn))
    return runs


def group_seeds(runs):
    """Group runs that differ only by seed. Returns list of dicts with stacked per-seed mean error curves."""
    groups = {}
    for r in runs:
        key = re.sub(r"_s\d+$", "", os.path.basename(r["dir"].rstrip("/")))
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        # per seed: median over test trajectories
        curves = np.stack([np.median(r["err"], 0) for r in rs])  # (n_seeds, T)
        unstable = np.array([diverged(r["err"]) for r in rs])
        eps = np.stack([r["eps"][-1] for r in rs])
        out.append(dict(key=key, cfg=rs[0]["cfg"], runs=rs, n=len(rs), curves=curves, eps=eps, unstable=unstable,
                        seeds=[r["cfg"]["seed"] for r in rs]))
    return out


def seed_summary(groups, horizons_frac=(0.25, 0.5, 1.0)):
    rows = []
    for g in groups:
        T = g["curves"].shape[1]
        row = dict(config=g["key"], seeds=g["n"], unstable=f"{g['unstable'].sum()}/{g['n']}", k=g["cfg"]["k"],
                   c=g["cfg"]["c"], res=g["cfg"]["res"],
                   eps_c=f"{g['eps'].mean():.2e} ± {g['eps'].std():.1e}")
        cs = g["curves"][~g["unstable"]] if (~g["unstable"]).any() else g["curves"]
        for f in horizons_frac:
            m = max(1, int(round(f * T)))
            v = cs[:, m - 1]
            row[f"err@{m}"] = f"{v.mean():.4f} ± {v.std():.4f}"
        v = cs.mean(1)
        row["err_mean"] = f"{v.mean():.4f} ± {v.std():.4f}"
        rows.append(row)
    return rows


def plot_seeds(groups, out, title, dt, group_key="c", lam=None, horizons_frac=(0.25, 0.5, 1.0)):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    groups = sorted(groups, key=lambda g: g["cfg"][group_key])
    for i, g in enumerate(groups):
        col = SEQ[min(i, len(SEQ) - 1)]
        st = g["curves"][~g["unstable"]] if (~g["unstable"]).any() else g["curves"]
        mu, sd = st.mean(0), st.std(0)
        t = (np.arange(len(mu)) + 1) * dt
        nu_ = int(g["unstable"].sum())
        lab = f"{group_key}={g['cfg'][group_key]} (n={len(st)}" + (f", +{nu_} unstable)" if nu_ else ")")
        axes[0].plot(t, mu, color=col, lw=2, label=lab)
        if g["n"] > 1:
            axes[0].fill_between(t, np.maximum(mu - sd, 1e-6), mu + sd, color=col, alpha=0.18, lw=0)
    if lam is not None:
        e0 = min(g["curves"].mean(0)[0] for g in groups)
        tt = np.linspace(dt, t[-1], 100)
        axes[0].plot(tt, e0 * np.exp(lam * tt), color=INK2, lw=1, ls="--", label=f"e^(λt), λ={lam:.3g}")
    axes[0].set_xlabel("rollout time"); axes[0].set_ylabel("nRMSE (median over test traj)"); axes[0].set_yscale("log")
    axes[0].set_title(title, fontsize=10, color=INK); axes[0].legend(fontsize=7, frameon=False); style(axes[0])
    cs = [g["cfg"][group_key] for g in groups]
    T = groups[0]["curves"].shape[1]
    for j, f in enumerate(horizons_frac):
        m = max(1, int(round(f * T)))
        st = [g["curves"][~g["unstable"]] if (~g["unstable"]).any() else g["curves"] for g in groups]
        mu = [x[:, m - 1].mean() for x in st]
        sd = [x[:, m - 1].std() for x in st]
        axes[1].errorbar(cs, mu, yerr=sd, fmt="o-", color=CAT[j], lw=2, ms=6, capsize=3, label=f"t={m * dt:g}")
    axes[1].errorbar(cs, [g["eps"].mean() for g in groups], yerr=[g["eps"].std() for g in groups], fmt="s--",
                     color=INK2, lw=1, ms=5, capsize=3, label="per-call ε_c (teacher forced)")
    axes[1].set_xscale("log", base=2); axes[1].set_yscale("log"); axes[1].set_xlabel(group_key)
    axes[1].set_ylabel("median nRMSE (mean ± std, stable seeds)"); axes[1].legend(fontsize=7, frameon=False); style(axes[1])
    fig.tight_layout(); os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out, dpi=300); plt.close(fig)


def summary(runs, horizons_frac=(0.1, 0.25, 0.5, 1.0)):
    rows = []
    for r in runs:
        em = r["err"].mean(0)
        n = len(em)
        row = dict(name=os.path.basename(r["dir"].rstrip("/")), k=r["cfg"]["k"], c=r["cfg"]["c"],
                   res=r["cfg"]["res"], eps_last=float(r["eps"][-1]), eps_first=float(r["eps"][0]),
                   time=r["met"]["train_time"])
        for f in horizons_frac:
            m = max(1, int(round(f * n)))
            row[f"err@{m}"] = float(em[m - 1])
        row["err_mean"] = float(em.mean())
        if r["dyn"]:
            row["ftle_truth"] = r["dyn"]["ftle_truth"]
            row["ftle_roll"] = r["dyn"]["ftle_rollout"]
        rows.append(row)
    return rows


def print_table(rows):
    keys = list(rows[0].keys())
    print(" | ".join(f"{k:>10s}" for k in keys))
    for r in rows:
        print(" | ".join(f"{v:>10.4g}" if isinstance(v, float) else f"{str(v):>10s}" for v in r.values()))


def plot_rollouts(runs, out, title, dt, group_key="c", logy=True, lam=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    runs = sorted(runs, key=lambda r: r["cfg"][group_key])
    for i, r in enumerate(runs):
        col = SEQ[min(i, len(SEQ) - 1)] if len(runs) <= len(SEQ) else plt.cm.Blues(0.3 + 0.7 * i / len(runs))
        em = r["err"].mean(0)
        t = (np.arange(len(em)) + 1) * dt
        axes[0].plot(t, em, color=col, lw=2, label=f"{group_key}={r['cfg'][group_key]}")
    if lam is not None:
        e0 = min(r["err"].mean(0)[0] for r in runs)
        t = np.linspace(dt, t[-1], 100)
        axes[0].plot(t, e0 * np.exp(lam * t), color=INK2, lw=1, ls="--", label=f"e^(λt), λ={lam:.3g}")
    axes[0].set_xlabel("rollout time")
    axes[0].set_ylabel("nRMSE (test mean)")
    if logy:
        axes[0].set_yscale("log")
    axes[0].set_title(title, fontsize=10, color=INK)
    axes[0].legend(fontsize=7, frameon=False)
    style(axes[0])
    cs = [r["cfg"][group_key] for r in runs]
    em_all = [r["err"].mean(0) for r in runs]
    n = len(em_all[0])
    for j, f in enumerate((0.25, 0.5, 1.0)):
        m = max(1, int(round(f * n)))
        axes[1].plot(cs, [e[m - 1] for e in em_all], "o-", color=CAT[j], lw=2, ms=6, label=f"t={m * dt:g}")
    axes[1].plot(cs, [r["eps"][-1] for r in runs], "s--", color=INK2, lw=1, ms=5, label="per-call ε_c (teacher forced)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel(group_key)
    axes[1].set_ylabel("nRMSE")
    axes[1].legend(fontsize=7, frameon=False)
    style(axes[1])
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--filter", default="")
    p.add_argument("--out", default=None)
    p.add_argument("--title", default=None)
    p.add_argument("--group", default="c")
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--linear", action="store_true")
    p.add_argument("--seeds", action="store_true", help="aggregate over seeds")
    a = p.parse_args()
    runs = load_runs(a.data, a.filter)
    if a.seeds:
        groups = group_seeds(runs)
        rows = seed_summary(groups)
        print_table(sorted(rows, key=lambda r: (r["res"], r["k"], r["c"])))
        if a.out:
            plot_seeds(groups, a.out, a.title or a.data, runs[0]["cfg"]["dt"], a.group, a.lam)
            print("saved", a.out)
        raise SystemExit
    rows = summary(runs)
    print_table(sorted(rows, key=lambda r: (r["res"], r["k"], r["c"])))
    if a.out:
        plot_rollouts(runs, a.out, a.title or a.data, runs[0]["cfg"]["dt"], a.group, not a.linear, a.lam)
        print("saved", a.out)
