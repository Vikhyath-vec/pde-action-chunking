"""Dataset for the nonlinear separation example: u_t = nu u_xx + 2B cos(x) u - gamma u^3, with the same
initial data and observation as generate_cosheat.py.

  python src/data/generate_cosheat_nonlinear.py  ->  data/cosheat_nl.pt"""
import math, sys
import numpy as np
import torch
sys.path[:0] = ["src", "experiments"]
from data.cosheat_nonlinear import Solver

NU, B, K, GAMMA, SIGMA, NM, DT, NF, S = 1.0, 1.5, 1.0, 1.0, 0.1, 24, 0.05, 401, 8


def main(n_train=1024, n_test=256, seed=0):
    rng = np.random.default_rng(seed)
    Btot = n_train + n_test
    a = np.zeros((Btot, NM))
    z = rng.standard_normal(Btot)
    a[:, 0] = z
    a[:, 1] = K * z + SIGMA * rng.standard_normal(Btot)
    a[:, 2] = SIGMA * rng.standard_normal(Btot)
    s = Solver(NU, B, GAMMA, NM, DT, substeps=50)
    coef = np.transpose(s.run(a, NF - 1), (1, 0, 2))                  # (B, NF, NM)
    assert np.all(np.isfinite(coef))
    x = 2 * math.pi * np.arange(S) / S
    field = coef[:, :, :1] * np.sin(x)[None, None, :]
    u = torch.tensor(field, dtype=torch.float32)
    meta = dict(pde="cosheat_nl", nu=NU, B=B, k=K, gamma=GAMMA, sigma=SIGMA, n_modes=NM, Lx=2 * math.pi, nx=S, save_nx=S,
                dt=DT, T=DT * (NF - 1), n_train=n_train, n_test=n_test, seed=seed, name="cosheat_nl", n_frames=NF, S=S,
                observed="mode 1 (sin x) only")
    torch.save(dict(train=u[:n_train], test=u[n_train:], meta=meta,
                    coef_test=torch.tensor(coef[n_train:, :, :4], dtype=torch.float32)), "data/cosheat_nl.pt")
    amp = np.abs(coef[:, :, 0])
    print("saved data/cosheat_nl.pt; median |a_1| at t=0, 1, 5, 20: " +
          ", ".join(f"{np.median(amp[:, round(t / DT)]):.3g}" for t in (0, 1, 5, 20)))


if __name__ == "__main__":
    main()
