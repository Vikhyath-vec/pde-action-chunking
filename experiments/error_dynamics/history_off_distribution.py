"""How far off the training distribution is a history model's next input after one call? The error in the next
input window, measured against the covariance of true k-frame histories (m^2 = 1 for a held-out true history).

  python experiments/error_dynamics/history_off_distribution.py"""
import glob, json, sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from eval.dynamics import load_run
from train.train1d import load_data

torch.set_num_threads(4)
import os
FLOOR = float(os.environ.get("FLOOR", 1e-10))
ONLY = os.environ.get("ONLY")
SETS = (("ks64", 16, "_b64k"), ("ks64", 16, "_long"), ("ks64", 16, ""), ("burgers", 16, "_b64k"),
        ("burgers", 32, "_b64k"), ("burgers", 32, "_long"))


def whitener(train, k, n_t=40):
    F = train.shape[1]
    ts = np.linspace(k - 1, F - 1, n_t).astype(int)
    Y = torch.cat([train[:, t - k + 1:t + 1].flatten(1) for t in ts]).double()
    mu = Y.mean(0)
    w, V = torch.linalg.eigh(torch.cov((Y - mu).T))
    w = w.clamp_min(FLOOR * w[-1])
    return mu, V / w.sqrt(), w


@torch.no_grad()
def main():
    out = {}
    for data, res, tag in (SETS[:1] + SETS[3:4] if ONLY else SETS):
        args = SimpleNamespace(data=data, res=res, obs="sub", stride=1)
        train, test, _ = load_data(args)
        test = test[:128]
        F, S = test.shape[1], test.shape[2]
        print(f"\n== {data}, {res} points, tag '{tag or '4k'}'")
        for rd0 in sorted(set(r.rsplit("_s", 1)[0] for r in glob.glob(f"runs/{data}/r{res}_k*_c*{tag}_s[0-2]"))):
            name = rd0.split("/")[-1]
            if (tag == "" and len(name.split("_")) != 3) or "fourier" in name:
                continue
            rows = []
            for rd in sorted(glob.glob(rd0 + "_s[0-2]")):
                model, cfg = load_run(rd, "cpu")
                k, c = cfg["k"], cfg["c"]
                mu, Wh, w = whitener(train, k)
                ts = np.linspace(k - 1, F - 1 - c, 12).astype(int)
                m2, chk, rel = [], [], []
                for t in ts:
                    hist = test[:, t - k + 1:t + 1]
                    full = torch.cat([hist, model(hist)], 1)[:, -k:]
                    true = test[:, t + c - k + 1:t + c + 1]
                    E = (full - true).flatten(1).double()
                    m2.append(((E @ Wh) ** 2).sum(1).mean().item() / (k * S))
                    chk.append((((true.flatten(1).double() - mu) @ Wh) ** 2).sum(1).mean().item() / (k * S))
                    rel.append((E.norm(dim=1) / true.flatten(1).norm(dim=1)).mean().item())
                rows.append(dict(run=rd, k=k, c=c, m=float(np.sqrt(np.mean(m2))), check=float(np.sqrt(np.mean(chk))),
                                 rel=float(np.mean(rel)), cond=float(w[-1] / w[0])))
            if rows:
                out[f"{data}_r{res}{tag}_{name}"] = rows
                print(f"  k={rows[0]['k']} c={rows[0]['c']:2d}: error in data-spread units " +
                      "/".join(f"{r['m']:.3g}" for r in rows) + "   plain relative error " +
                      "/".join(f"{r['rel']:.2g}" for r in rows) + f"   held-out check {rows[0]['check']:.2f}")
    if ONLY:
        return
    json.dump(out, open("experiments/error_dynamics/results/history_off_distribution.json", "w"), indent=1)
    print("saved experiments/error_dynamics/results/history_off_distribution.json")


if __name__ == "__main__":
    main()
