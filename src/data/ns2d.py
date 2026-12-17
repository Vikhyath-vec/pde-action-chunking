"""2D incompressible Navier-Stokes in vorticity form, pseudo-spectral with RK4 and an exact viscous factor.

  forcing="li"          unit square, f = 0.1 (sin(2 pi (x + y)) + cos(2 pi (x + y)))  (Li et al. 2021)
  forcing="kolmogorov"  2 pi square, vorticity forcing -n cos(n y), nu = 1/Re

  python src/data/ns2d.py     runs small convergence self-checks"""
import math
import torch


class NS2D:
    def __init__(self, n=128, nu=1e-3, dt=2.5e-3, device="cpu", dtype=torch.float64, L=1.0, forcing="li", n_force=4):
        self.n, self.nu, self.dt = n, nu, dt
        k = torch.fft.fftfreq(n, d=1.0 / n, device=device, dtype=dtype) * 2 * math.pi / L
        kr = torch.fft.rfftfreq(n, d=1.0 / n, device=device, dtype=dtype) * 2 * math.pi / L
        self.kx, self.ky = k[:, None], kr[None, :]                   # axis 0 = x, axis 1 = y
        k2 = self.kx ** 2 + self.ky ** 2
        self.k2 = k2
        self.ik2 = torch.where(k2 > 0, 1.0 / k2.clamp_min(1e-30), torch.zeros_like(k2))
        kmax = n // 3 * 2 * math.pi / L
        self.mask = ((self.kx.abs() <= kmax) & (self.ky.abs() <= kmax)).to(dtype)
        self.E = torch.exp(-nu * k2 * dt)
        self.E2 = torch.exp(-nu * k2 * dt / 2)
        g = torch.arange(n, device=device, dtype=dtype) / n
        X, Y = g[:, None], g[None, :]
        f = 0.1 * (torch.sin(2 * math.pi * (X + Y)) + torch.cos(2 * math.pi * (X + Y)))
        if forcing == "kolmogorov":
            f = (-n_force * torch.cos(n_force * 2 * math.pi * Y)).expand(n, n).clone()   # y = L * Y, L = 2 pi
        self.fh = torch.fft.rfft2(f)

    def nonlin(self, wh):
        psi = wh * self.ik2
        u = torch.fft.irfft2(1j * self.ky * psi, s=(self.n, self.n))       # u = psi_y
        v = torch.fft.irfft2(-1j * self.kx * psi, s=(self.n, self.n))      # v = -psi_x
        wx = torch.fft.irfft2(1j * self.kx * wh, s=(self.n, self.n))
        wy = torch.fft.irfft2(1j * self.ky * wh, s=(self.n, self.n))
        return (-torch.fft.rfft2(u * wx + v * wy) + self.fh) * self.mask

    def step(self, wh):
        E, E2, dt, N = self.E, self.E2, self.dt, self.nonlin
        k1 = N(wh)
        k2 = N(E2 * (wh + dt / 2 * k1))
        k3 = N(E2 * wh + dt / 2 * k2)
        k4 = N(E * wh + dt * E2 * k3)
        return E * wh + dt / 6 * (E * k1 + 2 * E2 * (k2 + k3) + k4)

    def run(self, w0, n_frames, substeps, save_n=None):
        """w0: (B, n, n) vorticity. Returns (B, n_frames + 1, save_n, save_n), frames `substeps` solver steps apart."""
        save_n = save_n or self.n
        s = self.n // save_n
        wh = torch.fft.rfft2(w0) * self.mask
        out = [w0[:, ::s, ::s].float().cpu()]
        for _ in range(n_frames):
            for _ in range(substeps):
                wh = self.step(wh)
            out.append(torch.fft.irfft2(wh, s=(self.n, self.n))[:, ::s, ::s].float().cpu())
        return torch.stack(out, 1)


def grf(B, n, device="cpu", dtype=torch.float64, seed=0, alpha=2.5, tau=7.0, amp=1.0):
    """Gaussian random field samples amp^2 N(0, tau^(2 alpha - 2) (-lap + tau^2)^-alpha) on the unit torus, zero mean.
    amp = sqrt(2) matches the normalization of Li et al.'s data generator."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.fft.fftfreq(n, d=1.0 / n).to(dtype)
    k2 = (k[:, None] ** 2 + k[None, :] ** 2) * 4 * math.pi ** 2
    sq = tau ** (alpha - 1) * (k2 + tau ** 2) ** (-alpha / 2) * n          # sqrt of the eigenvalues, FFT normalization
    sq[0, 0] = 0.0
    xi = torch.randn(B, n, n, generator=g, dtype=dtype)
    return (amp * torch.fft.ifft2(torch.fft.fft2(xi) * sq).real).to(device)


if __name__ == "__main__":
    torch.set_num_threads(4)
    w0 = grf(4, 64, seed=1)
    print(f"initial vorticity rms {w0.std():.3f}")
    T = 2.0
    ref = NS2D(64, dt=1.25e-3).run(w0, 1, round(T / 1.25e-3))[:, -1]
    for dt in (1e-2, 5e-3, 2.5e-3):
        a = NS2D(64, dt=dt).run(w0, 1, round(T / dt))[:, -1]
        print(f"dt {dt:g}: relative difference from dt=1.25e-3 at t={T}: {((a - ref).norm() / ref.norm()).item():.2e}")
    w0f = torch.fft.irfft2(torch.fft.rfft2(w0), s=(64, 64))
    up = torch.fft.irfft2(torch.nn.functional.pad(torch.fft.fftshift(torch.fft.fft2(w0), dim=(-2, -1)), (32, 32, 32, 32)).roll((-64, -64), (-2, -1)) * 4, s=(128, 128)) if False else None
    # resolution check: same initial field (band-limited to the 64 grid) solved at 64 and 128
    wh = torch.fft.fft2(w0)
    big = torch.zeros(4, 128, 128, dtype=torch.complex128)
    idx = torch.fft.fftfreq(64, d=1 / 64).long()
    big[:, idx[:, None], idx[None, :]] = wh * 4
    big[:, 32] = 0; big[:, :, 32] = 0; big[:, -32] = 0; big[:, :, -32] = 0
    w128 = torch.fft.ifft2(big).real
    w64 = w128[:, ::2, ::2]
    a = NS2D(64, dt=2.5e-3).run(w64, 1, round(T / 2.5e-3))[:, -1]
    b = NS2D(128, dt=2.5e-3).run(w128, 1, round(T / 2.5e-3), save_n=64)[:, -1]
    print(f"64 vs 128 grid at t={T}: relative difference {((a - b).norm() / b.norm()).item():.2e}")
    # an exact solution: with f = 0 and w = cos(2 pi m y) the nonlinear term vanishes and w decays as exp(-nu (2 pi m)^2 t)
    s = NS2D(64, nu=1e-2, dt=2.5e-3); s.fh = s.fh * 0
    y = torch.arange(64, dtype=torch.float64) / 64
    wl = torch.cos(2 * math.pi * 3 * y)[None, None, :].expand(1, 64, 64).clone()
    e = s.run(wl, 1, 400)[:, -1].double()
    print(f"shear-flow decay: error against the exact solution {(e - wl * math.exp(-1e-2 * (2 * math.pi * 3) ** 2 * 1.0)).abs().max().item():.2e}")
