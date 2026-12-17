"""Check the 2D Navier-Stokes solver (ns2d.NS2D) against a port of the solver in Li et al.'s FNO data
generator (Crank-Nicolson, time step 1e-4), from the same initial vorticity on the same grid.

  python src/data/check_ns2d.py"""
import math, sys
import torch
sys.path[:0] = ["src", "experiments"]
from data.ns2d import NS2D, grf

torch.set_default_dtype(torch.float64)


def li_solver(w0, f, visc, T, delta_t, record_steps):
    N = w0.size()[-1]
    k_max = math.floor(N / 2.0)
    steps = math.ceil(T / delta_t)
    w_h, f_h = torch.fft.fft2(w0), torch.fft.fft2(f)[None]
    record_time = math.floor(steps / record_steps)
    k_y = torch.cat((torch.arange(0, k_max), torch.arange(-k_max, 0)), 0).repeat(N, 1).to(w0.dtype)
    k_x = k_y.transpose(0, 1)
    lap = 4 * (math.pi ** 2) * (k_x ** 2 + k_y ** 2)
    lap[0, 0] = 1.0
    dealias = torch.logical_and(torch.abs(k_y) <= (2.0 / 3.0) * k_max, torch.abs(k_x) <= (2.0 / 3.0) * k_max).to(w0.dtype)[None]
    sol = []
    for j in range(steps):
        psi_h = w_h / lap
        q = torch.fft.ifft2(2j * math.pi * k_y * psi_h).real
        v = torch.fft.ifft2(-2j * math.pi * k_x * psi_h).real
        w_x = torch.fft.ifft2(2j * math.pi * k_x * w_h).real
        w_y = torch.fft.ifft2(2j * math.pi * k_y * w_h).real
        F_h = dealias * torch.fft.fft2(q * w_x + v * w_y)
        w_h = (-delta_t * F_h + delta_t * f_h + (1.0 - 0.5 * delta_t * visc * lap) * w_h) / (1.0 + 0.5 * delta_t * visc * lap)
        if (j + 1) % record_time == 0:
            sol.append(torch.fft.ifft2(w_h).real)
    return torch.stack(sol, 1)


def main():
    n = 64
    t = torch.linspace(0, 1, n + 1)[0:-1]
    X, Y = torch.meshgrid(t, t, indexing="ij")
    f = 0.1 * (torch.sin(2 * math.pi * (X + Y)) + torch.cos(2 * math.pi * (X + Y)))
    w0 = grf(4, n, seed=7, amp=2 ** 0.5)
    k = torch.fft.fftfreq(n, d=1.0 / n).abs()
    w0 = torch.fft.ifft2(torch.fft.fft2(w0) * ((k[:, None] <= 21) & (k[None, :] <= 21))).real   # both start band-limited
    for nu, T, frames in ((1e-3, 4.0, 8), (1e-5, 1.6, 8)):
        a = li_solver(w0, f, nu, T, 1e-4, frames)
        b = NS2D(n, nu=nu, dt=1e-3).run(w0, frames, round(T / frames / 1e-3))[:, 1:].double()
        rel = ((a - b).flatten(2).norm(dim=-1) / a.flatten(2).norm(dim=-1)).mean(0)
        print(f"nu = {nu:g}: relative difference at t = " + ", ".join(f"{T / frames * (i + 1):g}: {rel[i]:.1e}" for i in (0, 3, 7)),
              f"| vorticity rms at end {a[:, -1].std():.3f}", flush=True)


if __name__ == "__main__":
    main()
