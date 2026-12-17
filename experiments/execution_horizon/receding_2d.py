"""Receding-horizon execution on 2D Kolmogorov flow (32k-step models, no training). Along a row (one model, h varies)
only the number of calls changes. Down a column (h fixed, c varies) only the model changes. h = c is plain chunking.

  python experiments/execution_horizon/receding_2d.py"""
import glob, json, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from models.models2d import build_model2d
from kolmogorov_2d.spectrum import band

CS = (1, 2, 4, 8, 16)
T0, NT = 3, 16
IDX = {"t=5": 19, "t=12.5": 49, "t=23": 91}


def load(rd, dev):
    cfg = json.load(open(rd + "/config.json"))
    m = build_model2d(cfg["arch"], k=cfg["k"], c=cfg["c"], S=cfg["S"], h=cfg["h"], scale=cfg["scale"],
                      modes=cfg.get("modes") or None)
    m.load_state_dict(torch.load(rd + "/model.pt", map_location="cpu"))
    return m.to(dev).eval(), cfg


@torch.no_grad()
def rollout(model, u0, n, h):
    out, x = [], u0
    while sum(o.shape[1] for o in out) < n:
        y = model(x)[:, :h]
        out.append(y); x = y[:, -1:]
    return torch.cat(out, 1)[:, :n]


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    test = torch.load("data/kf40.pt")["test"][:NT].to(dev)
    truth = test[:, T0 + 1:]
    n = truth.shape[1]
    tband = float(band(truth[:8].cpu().numpy()).mean())
    res = {}
    for arch in ("unet", "ffno"):
        for c in CS:
            for h in [x for x in CS if x <= c]:
                rows = []
                for rd in sorted(glob.glob(f"runs/kf40/r64_{arch}2d_k1_c{c}_b32k_s*")):
                    model, _ = load(rd, dev)
                    pred = rollout(model, test[:, T0:T0 + 1], n, h)
                    err = ((pred - truth).pow(2).mean((-2, -1)) / truth.pow(2).mean((-2, -1))).sqrt()
                    err = torch.nan_to_num(err, nan=float("inf")).median(0).values.cpu().numpy()
                    with np.errstate(all="ignore"):
                        b = band(torch.nan_to_num(pred[:8, -1:], nan=1e150, posinf=1e150, neginf=-1e150).cpu().double().numpy())
                    rows.append(dict(run=rd, band_end=float(np.nan_to_num(b.mean(), nan=1e300, posinf=1e300) / tband),
                                     **{k: float(err[i]) for k, i in IDX.items()}))
                res[f"{arch}_c{c}_h{h}"] = rows
                print(f"{arch} trained c={c:2d} executed h={h:2d} ({-(-n // h):2d} calls): " + "  ".join(
                    f"{k} " + "/".join(f"{r[k]:.3g}" for r in rows) for k in IDX) +
                    "  band end/truth " + "/".join(f"{r['band_end']:.3g}" for r in rows), flush=True)
    json.dump(res, open("experiments/execution_horizon/results/receding_2d.json", "w"), indent=1)
    print("saved experiments/execution_horizon/results/receding_2d.json")


if __name__ == "__main__":
    main()
