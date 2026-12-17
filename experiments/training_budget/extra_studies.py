"""Tables and figures for several additional studies, written to results/extra_studies.json:

  ks64_transition    partial observation between 16 and 32 points (KS L = 64, Fourier truncation)
  ks22_budget        KS (L = 22) at 32k and 64k steps
  kdvb_budget        KdV-Burgers viscosity sweep at 16k steps
  memory_protocol    memory protocol at width 128, 2048 trajectories, 10k steps
  pushforward        pushforward training of history models (Burgers and KS L = 64 at coarse grids)
  own_rollouts       training on the model's own rollouts on KS (L = 22): DAgger and pushforward

  python experiments/training_budget/extra_studies.py"""
import glob, json, os
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu, ttest_ind
import sys
sys.path[:0] = ["src", "experiments"]
from eval.summarize import CAT, INK2, style, diverged

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7})
OUT = {}


def run(d, dt=None, hor=()):
    """One run: divergence, share of rollouts that blow up, teacher-forced error, medians at the horizons, survival."""
    z = np.load(f"{d}/eval.npz")
    e = z["err"]
    row = dict(div=diverged(e), part=float(((~np.isfinite(e)) | (e > 3)).any(1).mean()), eps=float(z["eps"][-1]),
               mean=float(np.median(e.mean(1))), err=[float(np.median(e[:, round(t / dt) - 1])) for t in hor] if dt else [])
    if dt:
        t = (np.arange(e.shape[1]) + 1) * dt
        row["surv"] = float(np.median([t[np.argmax(r > 0.5)] if (r > 0.5).any() else t[-1] for r in e]))
    if os.path.exists(f"{d}/dynamics.json"):
        row["ftle"] = json.load(open(f"{d}/dynamics.json"))["ftle_truth"]
    log = json.load(open(f"{d}/metrics.json"))["log"]
    row["loss_finite"] = bool(np.all(np.isfinite(log["loss"])))
    return row


def runs(pattern, dt=None, hor=()):
    return [run(d, dt, hor) for d in sorted(glob.glob(pattern)) if os.path.exists(f"{d}/eval.npz")]


def stable(rows):
    return [r for r in rows if not r["div"]]


def ms(values):
    return float(np.mean(values)), float(np.std(values))


def own_rollouts():
    print("\n=== Training on own rollouts: KS L=22, 4k steps, inputs x labels (error mean +- std over stable seeds)")
    groups = [("one-step", "r64_k1_c1"), ("one-step, input noise 1%", "r64_k1_c1_noise01"),
              ("one-step, solver noise 1%", "r64_k1_c1_snoise01"), ("one-step, pushforward", "r64_k1_c1_pfr"),
              ("one-step, DAgger", "r64_k1_c1_dagger"), ("8 frames", "r64_k1_c8"),
              ("8 frames, input noise 1%", "r64_k1_c8_noise01"), ("8 frames, solver noise 1%", "r64_k1_c8_snoise01"),
              ("8 frames, pushforward", "r64_k1_c8_pfr"), ("8 frames, DAgger", "r64_k1_c8_dagger")]
    res = {}
    for label, g in groups:
        rows = runs(f"runs/ks22/{g}_s[0-9]", 0.25, (12.25, 24.0))
        st = stable(rows)
        res[label] = dict(div=len(rows) - len(st), n=len(rows), ftle=(min(r["ftle"] for r in st), max(r["ftle"] for r in st)),
                          e12=ms([r["err"][0] for r in st]), e24=ms([r["err"][1] for r in st]),
                          eps=float(np.mean([r["eps"] for r in st])), part=max(r["part"] for r in st))
        print(f"{label:28s} {res[label]['div']}/{len(rows):<2d} exponent {res[label]['ftle'][0]:.3f}-{res[label]['ftle'][1]:.3f}  "
              f"t=12.25 {res[label]['e12'][0]:.4f}+-{res[label]['e12'][1]:.4f}  t=24 {res[label]['e24'][0]:.3f}+-{res[label]['e24'][1]:.3f}  "
              f"eps {res[label]['eps']:.2e}  worst partial {res[label]['part']:.2f}")
        res[label]["seeds"] = [r["err"][0] for r in st]
    p = lambda a, b: float(ttest_ind(res[a]["seeds"], res[b]["seeds"], equal_var=False).pvalue)
    for a, b in (("one-step, DAgger", "one-step, input noise 1%"), ("one-step, DAgger", "one-step, solver noise 1%"),
                 ("one-step, DAgger", "one-step"), ("one-step, pushforward", "one-step"),
                 ("one-step, pushforward", "one-step, input noise 1%"), ("one-step, DAgger", "8 frames"),
                 ("8 frames, DAgger", "8 frames"), ("8 frames, pushforward", "8 frames")):
        print(f"   {a} vs {b}: ratio {res[a]['e12'][0] / res[b]['e12'][0]:.2f}, Welch p={p(a, b):.3g}")
    print("   Fisher one-sided 0/10 vs 4/10:", round(fisher_exact([[4, 6], [0, 10]], alternative="greater")[1], 3))
    rounds = {}
    for g, seeds in (("r64_k1_c1_dagger", 10), ("r64_k1_c8_dagger", 5)):
        logs = [json.load(open(f"runs/ks22/{g}_s{s}/metrics.json"))["log"]["dagger"] for s in range(seeds)]
        rounds[g] = [dict(step=logs[0][i]["step"], err_median=float(np.median([l[i]["err_median"] for l in logs])),
                          err_p90=float(np.median([l[i]["err_p90"] for l in logs])),
                          kept=float(np.mean([l[i]["kept"] for l in logs]))) for i in range(len(logs[0]))]
        print("  ", g, "visited states vs truth:", [(r["step"], round(r["err_median"], 3), round(r["err_p90"], 3), round(r["kept"], 3)) for r in rounds[g]])
    OUT["own_rollouts"] = dict(table=res, rounds=rounds)


def pushforward():
    print("\n=== Pushforward on history models")
    table = {}
    for res_ in (16, 32):
        for k in (1, 4):
            base, pf = runs(f"runs/burgers/r{res_}_k{k}_c1_s[0-2]"), runs(f"runs/burgers/r{res_}_k{k}_c1_pf_s[0-2]")
            table[f"burgers_r{res_}_k{k}"] = dict(base=ms([r["mean"] for r in base]), pf=ms([r["mean"] for r in pf]),
                                                  eps_base=float(np.mean([r["eps"] for r in base])), eps_pf=float(np.mean([r["eps"] for r in pf])))
            print(f"Burgers {res_} points, {k} in: {table[f'burgers_r{res_}_k{k}']}, finite loss {all(r['loss_finite'] for r in pf)}")
        chunk = ms([r["mean"] for r in runs(f"runs/burgers/r{res_}_k1_c16_s[0-2]")])
        t1, t4 = table[f"burgers_r{res_}_k1"], table[f"burgers_r{res_}_k4"]
        print(f"   {res_} points: memory gain plain {t1['base'][0] / t4['base'][0]:.2f}, with pushforward {t1['pf'][0] / t4['pf'][0]:.2f}; "
              f"teacher-forced {t1['eps_base'] / t4['eps_base']:.2f} -> {t1['eps_pf'] / t4['eps_pf']:.2f}; 16 frames {chunk[0]:.3f}")
        table[f"burgers_r{res_}_c16"] = chunk
    for k, c in ((1, 1), (4, 1), (1, 8), (4, 8)):
        base, pf = runs(f"runs/ks64/r16_k{k}_c{c}_s[0-2]", 0.25, (2.5,)), runs(f"runs/ks64/r16_k{k}_c{c}_pf_s[0-2]", 0.25, (2.5,))
        row = dict(div_base=sum(r["div"] for r in base), div_pf=sum(r["div"] for r in pf),
                   part_base=[round(r["part"], 2) for r in base], part_pf=[round(r["part"], 2) for r in pf],
                   e_base=ms([r["err"][0] for r in base]), e_pf=ms([r["err"][0] for r in pf]),
                   surv_base=ms([r["surv"] for r in base]), surv_pf=ms([r["surv"] for r in pf]))
        table[f"ks64_r16_k{k}_c{c}"] = row
        print(f"KS L=64, 16 points, k={k}, c={c}: {row}, finite loss {all(r['loss_finite'] for r in pf)}")
    OUT["pushforward"] = table


def ks64_transition():
    print("\n=== KS L=64, Fourier truncation, 3 seeds")
    pts = (16, 20, 24, 28, 32)
    T = {(p, k, c): runs(f"runs/ks64/r{p}_fourier_k{k}_c{c}_s[0-2]", 0.25, (2.5, 10.0)) for p in pts for k in (1, 4) for c in (1, 8)}
    m = lambda p, k, c, q: float(np.mean([r[q] if q != "e" else r["err"][0] for r in T[p, k, c]]))
    rows = {}
    print("points chunk(pred) eps8/eps1 memory(c1) memory-tf memory(c8) both | survival k1c1 k4c1 k1c8 k4c8 | diverged | partial k4c1")
    for p in pts:
        rows[p] = dict(chunk=m(p, 1, 1, "e") / m(p, 1, 8, "e"), pred=8 * m(p, 1, 1, "eps") / m(p, 1, 8, "eps"),
                       eps_ratio=m(p, 1, 8, "eps") / m(p, 1, 1, "eps"), mem=m(p, 1, 1, "e") / m(p, 4, 1, "e"),
                       mem_tf=m(p, 1, 1, "eps") / m(p, 4, 1, "eps"), mem8=m(p, 1, 8, "e") / m(p, 4, 8, "e"),
                       both=m(p, 1, 1, "e") / m(p, 4, 8, "e"),
                       e={f"k{k}c{c}": ms([r["err"][0] for r in T[p, k, c]]) for k in (1, 4) for c in (1, 8)},
                       surv={f"k{k}c{c}": ms([r["surv"] for r in T[p, k, c]]) for k in (1, 4) for c in (1, 8)},
                       div={f"k{k}c{c}": sum(r["div"] for r in T[p, k, c]) for k in (1, 4) for c in (1, 8)},
                       part_k4c1=[round(r["part"], 2) for r in T[p, 4, 1]])
        r = rows[p]
        print(f"{p:3d}  {r['chunk']:.2f} ({r['pred']:.2f})  {r['eps_ratio']:.2f}  {r['mem']:.2f}  {r['mem_tf']:.2f}  {r['mem8']:.2f}  {r['both']:.2f} | "
              + " ".join(f"{r['surv'][x][0]:.1f}" for x in ("k1c1", "k4c1", "k1c8", "k4c8")) + f" | {r['div']} | {r['part_k4c1']}")
    OUT["ks64_transition"] = rows
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
    ax = axes[0]
    ax.axhline(1, color=INK2, ls="--", lw=1)
    ax.plot(pts, [rows[p]["chunk"] for p in pts], "o-", ms=4, lw=1.5, color=CAT[2], label="8-frame chunks (no history)")
    ax.plot(pts, [rows[p]["mem"] for p in pts], "s-", ms=4, lw=1.5, color=CAT[0], label="4-frame history (one-step)")
    ax.set_yscale("log"); ax.set_yticks((0.4, 0.6, 1, 1.5, 2, 3))
    ax.set_ylabel("error of plain one-step / error with it")
    ax.set_title("(a) Gain at t = 2.5", loc="left"); ax.legend(frameon=True, framealpha=1, edgecolor="none", loc="lower left")
    ax = axes[1]
    for key, label, col, mark, ls in (("k1c1", "one-step", CAT[3], "o", "-"), ("k4c1", "one-step, 4-frame history", CAT[0], "s", "-"),
                                      ("k1c8", "8 frames", CAT[2], "o", "--"), ("k4c8", "8 frames, 4-frame history", CAT[1], "s", "--")):
        ax.plot(pts, [rows[p]["surv"][key][0] for p in pts], marker=mark, ms=4, lw=1.5, ls=ls, color=col, label=label)
    ax.set_yscale("log"); ax.set_yticks((4, 8, 16, 32))
    ax.set_ylabel("survival time"); ax.set_title("(b) Time until the error exceeds 0.5", loc="left"); ax.legend(frameon=True, framealpha=1, edgecolor="none", loc="lower right")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for ax in axes:
        ax.axvline(22, color=INK2, ls=":", lw=1)
        ax.set_xticks(pts); ax.set_xlabel("grid points (dotted line: every unstable mode is visible to its right)")
        ax.yaxis.set_major_formatter(plain); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        style(ax)
    fig.tight_layout(); fig.savefig("experiments/partial_observation/figures/ks64_transition.png", dpi=300)
    print("saved experiments/partial_observation/figures/ks64_transition.png")


def budget():
    print("\n=== KS L=22, one-step vs 8 frames by budget")
    ks = {}
    for steps, tag in ((4000, ""), (16000, "_long"), (32000, "_b32k"), (64000, "_b64k")):
        r1, r8 = (runs(f"runs/ks22/r64_k1_c{c}{tag}_s[0-9]", 0.25, (6.25, 12.25, 24.0)) for c in (1, 8))
        s1, s8 = stable(r1), stable(r8)
        ks[steps] = dict(one=[x["err"][1] for x in s1], eight=[x["err"][1] for x in s8],
                         e1=ms([x["err"][1] for x in s1]), e8=ms([x["err"][1] for x in s8]),
                         e1_24=ms([x["err"][2] for x in s1]), e8_24=ms([x["err"][2] for x in s8]),
                         eps1=float(np.mean([x["eps"] for x in s1])), eps8=float(np.mean([x["eps"] for x in s8])),
                         div1=(len(r1) - len(s1), len(r1)), div8=(len(r8) - len(s8), len(r8)),
                         part1=max(x["part"] for x in r1 if not x["div"]))
        k = ks[steps]
        k["gap"], k["gap24"], k["pred"] = k["e1"][0] / k["e8"][0], k["e1_24"][0] / k["e8_24"][0], 8 * k["eps1"] / k["eps8"]
        print(f"{steps:6d}: one-step {k['e1'][0]:.4f}+-{k['e1'][1]:.4f} ({k['div1'][0]}/{k['div1'][1]} diverged, worst partial {k['part1']:.2f}), "
              f"8 frames {k['e8'][0]:.4f}+-{k['e8'][1]:.4f} ({k['div8'][0]}/{k['div8'][1]}), gap {k['gap']:.2f} (t=24: {k['gap24']:.2f}), "
              f"eps1 {k['eps1']:.2e} eps8 {k['eps8']:.2e} predicted gap {k['pred']:.2f}")
    print("\n=== KdV-Burgers viscosity sweep, 4k vs 16k steps")
    hor = (2.5, 4.5, 10.0, 19.0)
    kdvb = {}
    for nu in ("0", "0.03"):
        kdvb[nu] = {}
        for steps, tag in ((4000, ""), (16000, "_long")):
            T = {c: runs(f"runs/kdvb_nu{nu}/r64_k1_c{c}{tag}_s[0-9]", 0.1, hor) for c in (1, 2, 4, 8)}
            mean = {c: [float(np.mean([r["err"][j] for r in T[c]])) for j in range(4)] for c in T}
            std = {c: [float(np.std([r["err"][j] for r in T[c]])) for j in range(4)] for c in T}
            rng = np.random.default_rng(0)
            resample = []
            for j in range(4):
                wins = dict.fromkeys(T, 0)
                for _ in range(4000):
                    draw = {c: np.mean(rng.choice([r["err"][j] for r in T[c]], len(T[c]))) for c in T}
                    wins[min(draw, key=draw.get)] += 1
                resample.append({c: wins[c] / 4000 for c in T})
            eps = {c: float(np.mean([r["eps"] for r in T[c]])) for c in T}
            kdvb[nu][steps] = dict(n={c: len(T[c]) for c in T}, mean=mean, std=std, eps=eps, resample=resample,
                                   rel={c: [mean[c][j] / mean[1][j] for j in range(4)] for c in T},
                                   p18={str(hor[j]): float(mannwhitneyu([r["err"][j] for r in T[1]], [r["err"][j] for r in T[8]]).pvalue) for j in range(4)},
                                   div={c: sum(r["div"] for r in T[c]) for c in T}, part={c: max(r["part"] for r in T[c]) for c in T})
            d = kdvb[nu][steps]
            print(f"nu={nu} {steps} steps, seeds {d['n']}, eps/c " + " ".join(f"{c}:{eps[c] / c:.2e}" for c in eps) + f"  eps8/eps1 {eps[8] / eps[1]:.1f}")
            for j, t in enumerate(hor):
                print(f"   t={t}: " + " ".join(f"{c}:{mean[c][j]:.4f}({d['rel'][c][j]:.2f})" for c in T) + f"  best in resamples {d['resample'][j]}  1v8 p={d['p18'][str(t)]:.3g}")
        for c in (1, 8):
            print(f"   learning: {c} frames, error at t=4.5 falls {kdvb[nu][4000]['mean'][c][1] / kdvb[nu][16000]['mean'][c][1]:.1f}x, eps falls {kdvb[nu][4000]['eps'][c] / kdvb[nu][16000]['eps'][c]:.1f}x")
    OUT["ks22_budget"] = ks; OUT["kdvb_budget"] = kdvb
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    ax = axes[0]
    xs = sorted(ks)
    for key, label, col, mark in (("one", "one-step", CAT[0], "o"), ("eight", "8 frames per call", CAT[2], "s")):
        for x in xs:
            ax.scatter([x] * len(ks[x][key]), ks[x][key], s=9, color=col, alpha=0.45, linewidth=0, zorder=2)
        ax.plot(xs, [np.mean(ks[x][key]) for x in xs], marker=mark, ms=4, lw=1.5, color=col, label=label, zorder=3)
    for x in xs:
        ax.text(x, np.mean(ks[x]["one"]) * 1.55, f"{ks[x]['gap']:.1f}x", ha="center", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.0008, 0.09)
    ax.set_xticks(xs); ax.set_xticklabels(["4k", "16k", "32k", "64k"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("training steps"); ax.set_ylabel("rollout error at t = 12.25")
    ax.set_title("(a) KS (L = 22): one-step vs 8 frames", loc="left"); ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    ax.axhline(1, color=INK2, ls="--", lw=1)
    for nu, name, col in (("0", "KdV", CAT[3]), ("0.03", "viscosity 0.03", CAT[2])):
        for steps, ls, mark, lab in ((4000, "--", "o", "4k steps"), (16000, "-", "s", "16k steps")):
            d = kdvb[nu][steps]
            ax.plot((1, 2, 4, 8), [d["rel"][c][1] for c in (1, 2, 4, 8)], marker=mark, ms=4, lw=1.5, ls=ls, color=col, label=f"{name}, {lab}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks((1, 2, 4, 8)); ax.set_yticks((0.6, 0.8, 1, 1.5, 2))
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_formatter(plain); a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("frames per call"); ax.set_ylabel("error at t = 4.5 / one-step error")
    ax.set_title("(b) KdV-Burgers: 4k vs 16k steps", loc="left"); ax.legend(frameon=False)
    for ax in axes:
        style(ax)
    fig.tight_layout(); fig.savefig("experiments/training_budget/figures/budget.png", dpi=300)
    print("saved experiments/training_budget/figures/budget.png")


def memory_protocol():
    print("\n=== Memory protocol, mean error over frames 4-25")
    res = {}
    for r_ in (32, 64):
        for k in (1, 4):
            for c in (1, 4):
                row = {}
                for tag, name in (("memno", "small"), ("memnofull", "full")):
                    ds = [d for d in sorted(glob.glob(f"runs/ks_nu0.1/r{r_}_k{k}_c{c}_{tag}_s[0-2]")) if os.path.exists(f"{d}/eval.npz")]
                    if not ds:
                        continue
                    vals, blow = [], []
                    for d in ds:
                        e = np.load(f"{d}/eval.npz")["err"]
                        vals.append(float(e[:, :22].mean()))
                        blow.append(float(((~np.isfinite(e[:, :22])) | (e[:, :22] > 3)).any(1).mean()))
                    row[name] = dict(err=ms(vals), n=len(ds), blow_in_window=max(blow))
                res[f"r{r_}_k{k}_c{c}"] = row
                print(f"{r_} points, k={k}, c={c}: {row}")
    OUT["memory_protocol"] = res


if __name__ == "__main__":
    own_rollouts()
    pushforward()
    ks64_transition()
    budget()
    memory_protocol()
    json.dump(OUT, open("experiments/training_budget/results/extra_studies.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("saved experiments/training_budget/results/extra_studies.json")
