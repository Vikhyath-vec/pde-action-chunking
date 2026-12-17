"""Solver for u_t = nu u_xx + 2B cos(x) u - gamma u^3 on (0, pi) with u = 0 at both ends.

Sine-Galerkin with M modes. The linear part is integrated exactly with a matrix exponential and the cubic term
with integrating-factor RK4. gamma = 0 gives the linear problem."""
import numpy as np
from scipy.linalg import expm


def operator(nu, b, m):
    n = np.arange(1, m + 1)
    return np.diag(-nu * n ** 2.0) + b * (np.eye(m, k=1) + np.eye(m, k=-1))


class Solver:
    def __init__(self, nu=1.0, b=1.5, gamma=1.0, m=48, dt=0.05, substeps=50):
        self.m, self.gamma, self.dt = m, gamma, dt
        self.h = dt / substeps
        self.substeps = substeps
        L = operator(nu, b, m)
        self.L = L
        self.E = expm(self.h * L).T          # row-vector convention: a @ E
        self.E2 = expm(0.5 * self.h * L).T
        self.Eframe = expm(dt * L).T
        g = 4 * m
        x = np.arange(1, g + 1) * np.pi / (g + 1)
        self.S = np.sin(np.outer(np.arange(1, m + 1), x))            # (m, g): coefficients -> grid
        self.Sinv = self.S.T * (2.0 / (g + 1))                        # (g, m): grid -> coefficients

    def N(self, a):
        u = a @ self.S
        return -self.gamma * (u ** 3) @ self.Sinv

    def step(self, a):
        h, E, E2 = self.h, self.E, self.E2
        k1 = self.N(a)
        k2 = self.N((a + 0.5 * h * k1) @ E2)
        k3 = self.N(a @ E2 + 0.5 * h * k2)
        k4 = self.N(a @ E + h * (k3 @ E2))
        return a @ E + (h / 6.0) * (k1 @ E + 2.0 * (k2 + k3) @ E2 + k4)

    def frame(self, a):
        """Advance by one frame (dt). a: (..., m)."""
        if self.gamma == 0:
            return a @ self.Eframe
        for _ in range(self.substeps):
            a = self.step(a)
        return a

    def run(self, a, n_frames):
        """Returns (n_frames + 1, ..., m), frame 0 = a."""
        out = [a]
        for _ in range(n_frames):
            a = self.frame(a)
            out.append(a)
        return np.stack(out)


def profile(k, m):
    p = np.zeros(m)
    p[0], p[1] = 1.0, k
    return p
