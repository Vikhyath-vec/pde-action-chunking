"""Batched pseudo-spectral ETDRK4 solver for 1D periodic PDEs u_t = Lu + N(u) (Kassam & Trefethen 2005).

  KS           u_t + u u_x + u_xx + nu u_xxxx = 0
  Burgers      u_t + u u_x = nu u_xx
  Heat         u_t = nu u_xx
  KdV-Burgers  u_t + u u_x + beta u_xxx = nu u_xx
  Nikolaevskiy u_t + u u_x + d_xx [r - (1 + d_xx)^2] u = 0   (r passed as nu)

Written in torch, so the solver is differentiable."""
import math
import torch


def wavenumbers(nx, Lx, device="cpu"):
    return 2 * math.pi / Lx * torch.arange(nx // 2 + 1, dtype=torch.float64, device=device)


def linear_symbol(pde, q, nu, beta=0.0):
    if pde == "ks":
        return q ** 2 - nu * q ** 4
    if pde in ("burgers", "heat"):
        return -nu * q ** 2
    if pde == "kdvb":
        return (1j * beta * q ** 3 - nu * q ** 2).to(torch.complex128)
    if pde == "nik":
        return q ** 2 * (nu - (1 - q ** 2) ** 2)
    raise ValueError(pde)


class ETDRK4:
    def __init__(self, pde, nx, Lx, nu, h, device="cpu", M=64, beta=0.0):
        self.pde, self.nx, self.Lx, self.nu, self.h, self.beta = pde, nx, Lx, nu, h, beta
        q = wavenumbers(nx, Lx, device)
        Lk = linear_symbol(pde, q, nu, beta)
        self.E = torch.exp(h * Lk)
        self.E2 = torch.exp(h * Lk / 2)
        if torch.is_complex(Lk):
            # complex symbol: contour mean over the full circle
            r = torch.exp(2j * math.pi * (torch.arange(1, M + 1, dtype=torch.float64, device=device) - 0.5) / M)
            LR = h * Lk[:, None] + r[None, :]
            part = lambda z: z
        else:
            r = torch.exp(1j * math.pi * (torch.arange(1, M + 1, dtype=torch.float64, device=device) - 0.5) / M)
            LR = h * Lk[:, None].to(torch.complex128) + r[None, :]
            part = lambda z: z.real
        self.Q = h * part(torch.mean((torch.exp(LR / 2) - 1) / LR, dim=1))
        self.f1 = h * part(torch.mean((-4 - LR + torch.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, dim=1))
        self.f2 = h * part(torch.mean((2 + LR + torch.exp(LR) * (-2 + LR)) / LR ** 3, dim=1))
        self.f3 = h * part(torch.mean((-4 - 3 * LR - LR ** 2 + torch.exp(LR) * (4 - LR)) / LR ** 3, dim=1))
        k = torch.arange(nx // 2 + 1, device=device)
        self.dealias = (k < nx / 3).to(torch.float64)
        self.g = -0.5j * q * self.dealias  # N(v) = g * fft(u^2)

    def N(self, v):
        if self.pde == "heat":
            return torch.zeros_like(v)
        u = torch.fft.irfft(v, n=self.nx)
        return self.g * torch.fft.rfft(u * u)

    def step(self, v):
        Nv = self.N(v)
        a = self.E2 * v + self.Q * Nv
        Na = self.N(a)
        b = self.E2 * v + self.Q * Na
        Nb = self.N(b)
        c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self.N(c)
        return self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3

    def evolve(self, u0, dt_save, n_save):
        """u0: (B, nx) real. Returns (B, n_save + 1, nx), frame 0 = u0, frames every dt_save."""
        sub = round(dt_save / self.h)
        assert abs(sub * self.h - dt_save) < 1e-12, "dt_save must be a multiple of h"
        v = torch.fft.rfft(u0.to(torch.float64))
        out = [u0.to(torch.float64)]
        for _ in range(n_save):
            for _ in range(sub):
                v = self.step(v)
            out.append(torch.fft.irfft(v, n=self.nx))
        return torch.stack(out, dim=1)


class IMEXEuler(ETDRK4):
    """First-order semi-implicit Euler: v_{n+1} = (v_n + h N(v_n)) / (1 - h L). Used as a cheap classical baseline."""

    def __init__(self, pde, nx, Lx, nu, h, device="cpu", beta=0.0):
        self.pde, self.nx, self.Lx, self.nu, self.h, self.beta = pde, nx, Lx, nu, h, beta
        q = wavenumbers(nx, Lx, device)
        self.den = 1.0 / (1.0 - h * linear_symbol(pde, q, nu, beta))
        k = torch.arange(nx // 2 + 1, device=device)
        self.dealias = (k < nx / 3).to(torch.float64)
        self.g = -0.5j * q * self.dealias

    def step(self, v):
        return (v + self.h * self.N(v)) * self.den


def ic_memno_ks(B, nx, Lx, gen, n_waves=20, kmax=8):
    """Sum of n_waves sines with integer wavenumbers in 1..kmax, amplitudes U[-0.5, 0.5], random phases."""
    x = torch.arange(nx, dtype=torch.float64) * Lx / nx
    A = torch.rand(B, n_waves, 1, generator=gen, dtype=torch.float64) - 0.5
    k = torch.randint(1, kmax + 1, (B, n_waves, 1), generator=gen).to(torch.float64)
    phi = 2 * math.pi * torch.rand(B, n_waves, 1, generator=gen, dtype=torch.float64)
    return (A * torch.sin(2 * math.pi * k * x / Lx + phi)).sum(1)


def ic_random_fourier(B, nx, Lx, gen, K=6):
    """Random Fourier series with coefficients N(0, 1)/k for k = 1..K, normalized to max|u0| = 1."""
    x = torch.arange(nx, dtype=torch.float64) * Lx / nx
    k = torch.arange(1, K + 1, dtype=torch.float64)
    a = torch.randn(B, K, 1, generator=gen, dtype=torch.float64) / k[None, :, None]
    b = torch.randn(B, K, 1, generator=gen, dtype=torch.float64) / k[None, :, None]
    ph = 2 * math.pi * k[None, :, None] * x / Lx
    u = (a * torch.sin(ph) + b * torch.cos(ph)).sum(1)
    return u / u.abs().amax(-1, keepdim=True)


def ic_grf(B, nx, Lx, gen, alpha=2.0, tau=1.0, kmax=None):
    """Mean-zero Gaussian random field with spectrum ~ (tau^2 + q^2)^(-alpha), unit-ish RMS."""
    q = wavenumbers(nx, Lx)
    amp = (tau ** 2 + q ** 2) ** (-alpha / 2)
    amp[0] = 0.0
    if kmax is not None:
        amp[kmax + 1:] = 0.0
    z = torch.randn(B, nx // 2 + 1, generator=gen, dtype=torch.float64) + 1j * torch.randn(
        B, nx // 2 + 1, generator=gen, dtype=torch.float64)
    u = torch.fft.irfft(z * amp, n=nx)
    return u / u.pow(2).mean(-1, keepdim=True).sqrt().mean()


def fourier_resample(u, n_out):
    """Fourier truncation or zero-padding of periodic fields along the last axis."""
    n_in = u.shape[-1]
    v = torch.fft.rfft(u, dim=-1)
    m = n_out // 2
    if n_out < n_in:
        v = v[..., :m]
    else:
        v = torch.cat([v, torch.zeros(*v.shape[:-1], m + 1 - v.shape[-1], dtype=v.dtype, device=v.device)], -1)
    return torch.fft.irfft(v, n=n_out, dim=-1) * (n_out / n_in)
