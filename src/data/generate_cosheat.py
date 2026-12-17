"""Dataset for the linear separation example: u_t = nu u_xx + 2B cos(x) u on odd 2 pi-periodic functions,
solved exactly in the sine basis. Only the coarsest mode is stored (the field a_1(t) sin(x) on 8 points).

  python src/data/generate_cosheat.py  ->  data/cosheat.pt"""
import math
import numpy as np
import torch
from scipy.linalg import expm

NU, B, K, SIGMA, NM, DT, NF, S = 1.0, 1.5, 1.0, 0.1, 48, 0.05, 401, 8


def main(n_train=1024, n_test=256, seed=0):
    n = np.arange(1, NM + 1)
    L = np.diag(-NU * n ** 2.0) + B * (np.eye(NM, k=1) + np.eye(NM, k=-1))
    M = expm(DT * L)
    rng = np.random.default_rng(seed)
    Btot = n_train + n_test
    a = np.zeros((Btot, NM))
    z = rng.standard_normal(Btot)
    a[:, 0] = z
    a[:, 1] = K * z + SIGMA * rng.standard_normal(Btot)
    a[:, 2] = SIGMA * rng.standard_normal(Btot)
    coef = np.zeros((Btot, NF, NM))
    coef[:, 0] = a
    for f in range(1, NF):
        coef[:, f] = coef[:, f - 1] @ M.T
    x = 2 * math.pi * np.arange(S) / S
    field = coef[:, :, :1] * np.sin(x)[None, None, :]          # observed: mode 1 only
    u = torch.tensor(field, dtype=torch.float32)
    meta = dict(pde="cosheat", nu=NU, B=B, k=K, sigma=SIGMA, n_modes=NM, Lx=2 * math.pi, nx=S, save_nx=S, dt=DT,
                T=DT * (NF - 1), n_train=n_train, n_test=n_test, seed=seed, name="cosheat", n_frames=NF, S=S,
                observed="mode 1 (sin x) only", lambda_max=float(np.linalg.eigvalsh(L)[-1]))
    torch.save(dict(train=u[:n_train], test=u[n_train:], meta=meta,
                    coef_test=torch.tensor(coef[n_train:, :, :4], dtype=torch.float32)), "data/cosheat.pt")
    h = coef[:, :, 0] / coef[:, :1, 0]
    print(f"saved data/cosheat.pt; lambda_max {meta['lambda_max']:.3f}; median observed amplitude ratio at "
          f"t=0.05 {np.median(h[:, 1]):.4f}, t=0.5 {np.median(h[:, 10]):.4f}, t=20 {np.median(h[:, -1]):.2e}")


if __name__ == "__main__":
    main()
