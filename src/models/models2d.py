"""2D FFNO and U-Net with the same interface as models1d.py: (B, k, H, W) -> (B, c, H, W), periodic."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConvAxis(nn.Module):
    def __init__(self, h, modes, dim):
        super().__init__()
        self.modes, self.dim = modes, dim
        w = torch.empty(h, h, modes, 2)
        nn.init.xavier_normal_(w)
        self.w = nn.Parameter(w)

    def forward(self, v):
        n = v.shape[self.dim]
        vf = torch.fft.rfft(v, dim=self.dim)
        m = min(self.modes, vf.shape[self.dim])
        w = torch.view_as_complex(self.w[:, :, :m])
        if self.dim == -1:
            of = torch.einsum("bixm,iom->boxm", vf[..., :m], w)
        else:
            of = torch.einsum("bimy,iom->bomy", vf[..., :m, :], w)
        return torch.fft.irfft(of, n=n, dim=self.dim)


class FFNOLayer2d(nn.Module):
    def __init__(self, h, modes, expand=4):
        super().__init__()
        self.kx, self.ky = SpectralConvAxis(h, modes, -2), SpectralConvAxis(h, modes, -1)
        self.w1, self.w2 = nn.Conv2d(h, expand * h, 1), nn.Conv2d(expand * h, h, 1)

    def forward(self, v):
        return v + self.w2(F.gelu(self.w1(self.kx(v) + self.ky(v))))


def _grid(u):
    B, _, H, W = u.shape
    gx = torch.linspace(0, 1, H + 1, device=u.device)[:-1].view(1, 1, H, 1).expand(B, 1, H, W)
    gy = torch.linspace(0, 1, W + 1, device=u.device)[:-1].view(1, 1, 1, W).expand(B, 1, H, W)
    return gx, gy


class FFNO2d(nn.Module):
    def __init__(self, k=1, c=1, S=64, h=64, modes=None, n_layers=4, scale=1.0, **_):
        super().__init__()
        self.k, self.c = k, c
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.lift = nn.Conv2d(k + 2, h, 1)
        self.layers = nn.ModuleList([FFNOLayer2d(h, modes or S // 2) for _ in range(n_layers)])
        self.proj = nn.Conv2d(h, c, 1)

    def forward(self, u):
        v = self.lift(torch.cat([u / self.scale, *_grid(u)], 1))
        for l in self.layers:
            v = l(v)
        return self.proj(v) * self.scale


class ResBlock2d(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, cin), nn.GroupNorm(8, cout)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, padding_mode="circular")
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, v):
        return self.skip(v) + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(v))))))


class UNet2d(nn.Module):
    def __init__(self, k=1, c=1, S=64, h=32, scale=1.0, **_):
        super().__init__()
        self.k, self.c = k, c
        self.register_buffer("scale", torch.tensor(float(scale)))
        conv = lambda a, b, s=1: nn.Conv2d(a, b, 3, stride=s, padding=1, padding_mode="circular")
        seq = lambda *b: nn.Sequential(*b)
        self.lift = conv(k + 2, h)
        self.d1 = seq(ResBlock2d(h, h), ResBlock2d(h, h))
        self.down1 = conv(h, 2 * h, 2)
        self.d2 = seq(ResBlock2d(2 * h, 2 * h), ResBlock2d(2 * h, 2 * h))
        self.down2 = conv(2 * h, 4 * h, 2)
        self.mid = seq(ResBlock2d(4 * h, 4 * h), ResBlock2d(4 * h, 4 * h))
        self.up2 = conv(4 * h, 2 * h)
        self.u2 = seq(ResBlock2d(4 * h, 2 * h), ResBlock2d(2 * h, 2 * h))
        self.up1 = conv(2 * h, h)
        self.u1 = seq(ResBlock2d(2 * h, h), ResBlock2d(h, h))
        self.proj = seq(nn.GroupNorm(8, h), nn.GELU(), nn.Conv2d(h, c, 1))

    def forward(self, u):
        v1 = self.d1(self.lift(torch.cat([u / self.scale, *_grid(u)], 1)))
        v2 = self.d2(self.down1(v1))
        v = self.mid(self.down2(v2))
        v = self.u2(torch.cat([self.up2(F.interpolate(v, scale_factor=2, mode="nearest")), v2], 1))
        v = self.u1(torch.cat([self.up1(F.interpolate(v, scale_factor=2, mode="nearest")), v1], 1))
        return self.proj(v) * self.scale


def build_model2d(arch, **kw):
    return (UNet2d if arch == "unet" else FFNO2d)(**kw)
