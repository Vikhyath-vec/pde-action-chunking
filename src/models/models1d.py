"""1D models that take k history frames and predict a chunk of c frames.

  FFNO1d               factorized Fourier neural operator (Tran et al. 2023), (B, k, S) -> (B, c, S)
  MemFFNO1d            FFNO with a memory layer across calls (as in MemNO), (B, T, S) -> (B, T, c, S)
  FlowMemFFNO1d        flow-map chunk decoder
  CoupledChunkFFNO1d   chunk frames refined jointly
  DiffusionChunkFFNO1d chunk frames produced by joint denoising
  UNet1d               periodic 1D U-Net"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, h, modes):
        super().__init__()
        self.modes = modes
        w = torch.empty(h, h, modes, 2)
        nn.init.xavier_normal_(w)
        self.w = nn.Parameter(w)

    def forward(self, v):
        S = v.shape[-1]
        vf = torch.fft.rfft(v, dim=-1)
        m = min(self.modes, vf.shape[-1])
        w = torch.view_as_complex(self.w[:, :, :m])
        of = torch.einsum("bim,iom->bom", vf[..., :m], w)
        return torch.fft.irfft(of, n=S, dim=-1)


class FFNOLayer(nn.Module):
    """l(v) = v + W2 gelu(W1 K[v])"""

    def __init__(self, h, modes, expand=4, spectral_norm=False):
        super().__init__()
        self.K = SpectralConv1d(h, modes)
        self.w1 = nn.Conv1d(h, expand * h, 1)
        self.w2 = nn.Conv1d(expand * h, h, 1)
        if spectral_norm:
            self.w1 = nn.utils.parametrizations.spectral_norm(self.w1)
            self.w2 = nn.utils.parametrizations.spectral_norm(self.w2)

    def forward(self, v):
        return v + self.w2(F.gelu(self.w1(self.K(v))))


class FFNO1d(nn.Module):
    def __init__(self, k=1, c=1, S=64, h=128, modes=None, n_layers=4, expand=4, scale=1.0,
                 residual=False, spectral_norm=False):
        super().__init__()
        self.k, self.c, self.residual = k, c, residual
        modes = modes or S // 2
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.lift = nn.Conv1d(k + 1, h, 1)
        self.layers = nn.ModuleList([FFNOLayer(h, modes, expand, spectral_norm) for _ in range(n_layers)])
        self.proj = nn.Conv1d(h, c, 1)

    def forward(self, u_hist):
        """u_hist: (B, k, S) -> (B, c, S)"""
        B, k, S = u_hist.shape
        x = torch.linspace(0, 1, S + 1, device=u_hist.device)[:-1].expand(B, 1, S)
        v = self.lift(torch.cat([u_hist / self.scale, x], dim=1))
        for layer in self.layers:
            v = layer(v)
        out = self.proj(v) * self.scale
        if self.residual:
            out = out + u_hist[:, -1:]
        return out


class MemFFNO1d(nn.Module):
    """FFNO with one causal sequence layer in the middle that runs along time at every grid point and carries
    memory across calls.

      forward(u)  : (B, T, S) true frames, one per call -> (B, T, c, S); call j sees frames 0..j
      step(u, st) : (B, S) frame + memory state -> (B, c, S), new state

    memory: 'lstm', 'gru', 's4d' (diagonal S4, 64 states) or 'none' (plain FFNO). The memory layer is residual."""

    def __init__(self, c=1, S=64, h=128, modes=None, n_layers=4, expand=4, scale=1.0, memory="lstm", mem_pos=None):
        super().__init__()
        self.k, self.c, self.memory = 1, c, memory
        modes = modes or S // 2
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.lift = nn.Conv1d(2, h, 1)
        self.layers = nn.ModuleList([FFNOLayer(h, modes, expand) for _ in range(n_layers)])
        self.mem_pos = n_layers // 2 if mem_pos is None else mem_pos  # memory after this many FFNO layers
        if memory == "s4d":
            n = 32                                                      # N // 2 conjugate pairs, N = 64 states
            self.s4_log_dt = nn.Parameter(torch.rand(h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.s4_C = nn.Parameter(torch.view_as_real(torch.randn(h, n, dtype=torch.cfloat)))
            self.s4_log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(h, n)))
            self.s4_A_imag = nn.Parameter(math.pi * torch.arange(n).float().repeat(h, 1))
            self.s4_D = nn.Parameter(torch.randn(h))
            self.s4_out = nn.Linear(h, 2 * h)
        elif memory != "none":
            self.rnn = (nn.LSTM if memory == "lstm" else nn.GRU)(h, h, batch_first=True)
            self.rnn_out = nn.Linear(h, h)
        self.proj = nn.Conv1d(h, c, 1)

    def _pre(self, u):  # (N, S) -> (N, h, S)
        N, S = u.shape
        x = torch.linspace(0, 1, S + 1, device=u.device)[:-1].expand(N, 1, S)
        v = self.lift(torch.cat([u[:, None] / self.scale, x], dim=1))
        for layer in self.layers[:self.mem_pos]:
            v = layer(v)
        return v

    def _post(self, v):  # (N, h, S) -> (N, c, S)
        for layer in self.layers[self.mem_pos:]:
            v = layer(v)
        return self.proj(v) * self.scale

    def _mem(self, v, B, T, state=None):  # v: (B*T, h, S), time-major inside each trajectory
        if self.memory == "none":
            return v, None
        S, h = v.shape[-1], v.shape[1]
        seq = v.view(B, T, h, S).permute(0, 3, 1, 2).reshape(B * S, T, h)
        if self.memory == "s4d":
            out, state = self._s4d(seq, state)
            seq = seq + out
        else:
            out, state = self.rnn(seq, state)
            seq = seq + self.rnn_out(out)
        return seq.view(B, S, T, h).permute(0, 2, 3, 1).reshape(B * T, h, S), state

    def _s4d(self, u, state=None):
        """S4D layer. u: (M, T, h). Uses the convolution kernel when there is no state (training) and the equivalent
        recurrence when stepping. Returns the output and the state (M, h, n) complex."""
        M, T, h = u.shape
        A = -torch.exp(self.s4_log_A_real) + 1j * self.s4_A_imag                 # (h, n)
        dtA = A * torch.exp(self.s4_log_dt)[:, None]
        E, Bq, C = torch.exp(dtA), (torch.exp(dtA) - 1.0) / A, torch.view_as_complex(self.s4_C)
        if state is None and T > 1:
            lag = torch.arange(T, device=u.device)
            K = 2 * torch.einsum("hn,hnl->hl", C * Bq, torch.exp(dtA[..., None] * lag)).real    # (h, T)
            d = lag[:, None] - lag[None, :]                                           # t - s
            Kts = K[:, d.clamp_min(0)] * (d >= 0)                                     # (h, T, T) causal
            y = torch.einsum("msh,hts->mth", u, Kts)
        else:
            x = torch.zeros(M, h, E.shape[1], dtype=E.dtype, device=u.device) if state is None else state
            ys = []
            for t in range(T):
                x = E * x + Bq * u[:, t, :, None]
                ys.append(2 * (C * x).sum(-1).real)
            y, state = torch.stack(ys, 1), x
        y = torch.nn.functional.gelu(y + u * self.s4_D)
        a, b = self.s4_out(y).chunk(2, dim=-1)
        return a * torch.sigmoid(b), state

    def forward(self, u):
        B, T, S = u.shape
        v, _ = self._mem(self._pre(u.reshape(B * T, S)), B, T)
        return self._post(v).view(B, T, self.c, S)

    def step(self, u, state=None):
        v, state = self._mem(self._pre(u), u.shape[0], 1, state)
        return self._post(v), state


class FlowMemFFNO1d(MemFFNO1d):
    """Flow-map decoder: from a frame u_s, predicts u(s + j) = u_s + j * G(u_s, j) for j = 1..tau.
    The layers after the memory are FiLM-conditioned on j / tau. Same interface as MemFFNO1d with c = tau."""

    def __init__(self, tau=8, S=64, h=128, modes=None, n_layers=4, expand=4, scale=1.0, memory="none", mem_pos=None):
        super().__init__(c=1, S=S, h=h, modes=modes, n_layers=n_layers, expand=expand, scale=scale, memory=memory, mem_pos=mem_pos)
        self.c = self.tau = tau
        self.film = nn.ModuleList([nn.Sequential(nn.Linear(1, h), nn.GELU(), nn.Linear(h, 2 * h)) for _ in self.layers[self.mem_pos:]])
        for f in self.film:
            nn.init.zeros_(f[2].weight)
            with torch.no_grad():
                f[2].bias.copy_(torch.cat([torch.ones(h), torch.zeros(h)]))

    def _flow(self, v, u):  # v: (N, h, S) features after the memory, u: (N, S) -> (N, tau, S)
        N, h, S = v.shape
        j = torch.arange(1, self.tau + 1, device=v.device, dtype=v.dtype)
        v = v[:, None].expand(N, self.tau, h, S).reshape(N * self.tau, h, S)
        dt = (j / self.tau).repeat(N)[:, None]
        for layer, film in zip(self.layers[self.mem_pos:], self.film):
            g, b = film(dt).chunk(2, dim=-1)
            v = g[:, :, None] * layer(v) + b[:, :, None]
        G = (self.proj(v) * self.scale).view(N, self.tau, S)
        return u[:, None] + j[None, :, None] * G

    def forward(self, u):
        B, T, S = u.shape
        flat = u.reshape(B * T, S)
        v, _ = self._mem(self._pre(flat), B, T)
        return self._flow(v, flat).view(B, T, self.tau, S)

    def step(self, u, state=None):
        v, state = self._mem(self._pre(u), u.shape[0], 1, state)
        return self._flow(v, u), state


ATT_BLOCK = 32768  # rows per attention call


class CoupledChunkFFNO1d(MemFFNO1d):
    """Chunk decoder whose c frames are refined jointly. The trunk first produces a chunk as MemFFNO1d does,
    then each of `refine` rounds adds a correction to all frames at once:

        y <- y + R_k(y, v),   k = 1..refine

    mix: 'none' (per-frame refinement, no coupling), 'conv' (depthwise conv along the chunk) or 'attn'
    (self-attention along the chunk). Same interface as MemFFNO1d."""

    def __init__(self, c=8, S=64, h=128, modes=None, n_layers=4, expand=4, scale=1.0, memory="none",
                 mem_pos=None, refine=2, mix="conv", r_layers=1, causal=False):
        super().__init__(c=c, S=S, h=h, modes=modes, n_layers=n_layers, expand=expand, scale=scale,
                         memory=memory, mem_pos=mem_pos)
        self.refine, self.mix, self.causal = refine, mix, causal
        modes = modes or S // 2
        self.r_lift = nn.ModuleList()        # (chunk frame + trunk features) -> h
        self.r_space = nn.ModuleList()       # spatial FFNO layers, applied per frame
        self.r_mix = nn.ModuleList()         # coupling along the chunk axis
        self.r_out = nn.ModuleList()         # h -> one correction channel per frame
        for _ in range(refine):
            self.r_lift.append(nn.Conv1d(h + 1, h, 1))
            self.r_space.append(nn.ModuleList([FFNOLayer(h, modes, expand) for _ in range(r_layers)]))
            if mix == "conv":
                self.r_mix.append(nn.Conv1d(h, h, 2 * c - 1, padding=c - 1, groups=h))
            elif mix == "attn":
                self.r_mix.append(nn.MultiheadAttention(h, 1, batch_first=True))
            else:
                self.r_mix.append(nn.Identity())
            out = nn.Conv1d(h, 1, 1)
            nn.init.zeros_(out.weight); nn.init.zeros_(out.bias)   # every round starts as the identity
            self.r_out.append(out)

    def _couple(self, z, k):
        """z: (N, c, h, S) -> (N, c, h, S), mixing along the chunk axis at each grid point."""
        if self.mix == "none":
            return z
        N, c, h, S = z.shape
        if self.mix == "conv":
            u = z.permute(0, 3, 2, 1).reshape(N * S, h, c)
            out = self.r_mix[k](u)
            if self.causal:                                        # drop the taps that read future frames
                out = out[..., :c]
            return out.view(N, S, h, c).permute(0, 3, 2, 1)
        u = z.permute(0, 3, 1, 2).reshape(N * S, c, h)             # (N*S, c, h) tokens = frames
        # split into blocks: CUDA attention kernels cap the batch size
        att = self.r_mix[k]
        amask = torch.triu(torch.ones(c, c, device=z.device, dtype=torch.bool), diagonal=1) if self.causal else None
        outs = [att(b, b, b, attn_mask=amask, need_weights=False)[0] for b in u.split(ATT_BLOCK)]
        return torch.cat(outs, dim=0).view(N, S, c, h).permute(0, 2, 3, 1)

    def _decode(self, v):
        """v: (N, h, S) trunk features -> (N, c, S). The initial chunk, then `refine` joint rounds."""
        y = self._post(v)  # (N, c, S)
        N, c, S = y.shape
        for k in range(self.refine):
            z = self.r_lift[k](torch.cat([y.reshape(N * c, 1, S) / self.scale,
                                          v[:, None].expand(N, c, v.shape[1], S).reshape(N * c, -1, S)], dim=1))
            for layer in self.r_space[k]:
                z = layer(z)
            z = z + self._couple(z.view(N, c, -1, S), k).reshape(N * c, -1, S)
            y = y + self.r_out[k](z).view(N, c, S) * self.scale
        return y

    def forward(self, u):
        B, T, S = u.shape
        flat = u.reshape(B * T, S)
        v, _ = self._mem(self._pre(flat), B, T)
        return self._decode(v).view(B, T, self.c, S)

    def step(self, u, state=None):
        v, state = self._mem(self._pre(u), u.shape[0], 1, state)
        return self._decode(v), state


class DiffusionChunkFFNO1d(MemFFNO1d):
    """Chunk decoder that produces the c frames of a call by joint denoising.

    The trunk runs once and gives conditioning features v. One shared block, FiLM-conditioned on the step,
    is applied `steps` times and can mix along the chunk axis. Trained with an x0 objective on a cosine
    schedule, sampled with deterministic DDIM updates.

    causal: frame j only sees frames <= j. chunk_pos: learned embedding per chunk position.
    Same interface as MemFFNO1d."""

    def __init__(self, c=8, S=64, h=128, modes=None, n_layers=4, expand=4, scale=1.0, memory="none",
                 mem_pos=None, steps=4, mix="attn", causal=False, r_layers=1, chunk_pos=False):
        super().__init__(c=c, S=S, h=h, modes=modes, n_layers=n_layers, expand=expand, scale=scale,
                         memory=memory, mem_pos=mem_pos)
        self.steps, self.mix, self.causal = steps, mix, causal
        modes = modes or S // 2
        self.d_lift = nn.Conv1d(h + 1, h, 1)                        # (noisy frame + trunk features) -> h
        self.d_space = nn.ModuleList([FFNOLayer(h, modes, expand) for _ in range(r_layers)])
        if mix == "conv":
            self.d_mix = nn.Conv1d(h, h, 2 * c - 1, padding=c - 1, groups=h)
        elif mix == "attn":
            self.d_mix = nn.MultiheadAttention(h, 1, batch_first=True)
        else:
            self.d_mix = nn.Identity()
        self.d_film = nn.Sequential(nn.Linear(1, h), nn.GELU(), nn.Linear(h, 2 * h))
        nn.init.zeros_(self.d_film[-1].weight); nn.init.zeros_(self.d_film[-1].bias)
        with torch.no_grad():                                        # start as the identity modulation
            self.d_film[-1].bias[:h] = 1.0
        self.d_out = nn.Conv1d(h, 1, 1)
        # without a position embedding the chunk positions are indistinguishable
        self.d_pos = nn.Parameter(torch.randn(c, h) * 0.02) if chunk_pos else None
        # cosine schedule, abar[0] = 1 (clean) ... abar[steps] ~ 0 (pure noise)
        k = torch.arange(steps + 1, dtype=torch.float32) / steps
        f = torch.cos((k + 0.008) / 1.008 * math.pi / 2) ** 2
        self.register_buffer("abar", (f / f[0]).clamp(1e-4, 1.0))

    def _couple(self, z):
        """z: (N, c, h, S) -> (N, c, h, S), mixing along the chunk axis at each grid point."""
        if self.mix == "none":
            return z
        N, c, h, S = z.shape
        if self.mix == "conv":
            u = z.permute(0, 3, 2, 1).reshape(N * S, h, c)
            out = self.d_mix(u)
            if self.causal:                                          # drop the taps that read future frames
                out = out[..., :c]
            return out.view(N, S, h, c).permute(0, 3, 2, 1)
        u = z.permute(0, 3, 1, 2).reshape(N * S, c, h)               # tokens along the chunk axis
        mask = None
        if self.causal:
            mask = torch.triu(torch.ones(c, c, device=z.device, dtype=torch.bool), diagonal=1)
        outs = [self.d_mix(b, b, b, attn_mask=mask, need_weights=False)[0] for b in u.split(ATT_BLOCK)]
        return torch.cat(outs, dim=0).view(N, S, c, h).permute(0, 2, 3, 1)

    def denoise(self, y, v, k):
        """One denoising pass. y: (N, c, S) noisy chunk in normalised units, v: (N, h, S), k: step index in [0, 1].

        Returns the predicted clean chunk, in normalised units."""
        N, c, S = y.shape
        z = self.d_lift(torch.cat([y.reshape(N * c, 1, S),
                                   v[:, None].expand(N, c, v.shape[1], S).reshape(N * c, -1, S)], dim=1))
        if self.d_pos is not None:
            z = z + self.d_pos[None].expand(N, c, -1).reshape(N * c, -1, 1)
        for layer in self.d_space:
            z = layer(z)
        g, b = self.d_film(k.view(-1, 1)).chunk(2, dim=-1)            # (N, h) each
        g = g[:, None].expand(N, c, -1).reshape(N * c, -1, 1)
        b = b[:, None].expand(N, c, -1).reshape(N * c, -1, 1)
        z = g * z + b
        z = z + self._couple(z.view(N, c, -1, S)).reshape(N * c, -1, S)
        return self.d_out(z).view(N, c, S)

    def diffusion_targets(self, y0, v, gen=None):
        """Training step. y0: (N, c, S) true chunk in physical units. Returns (prediction, target), both physical."""
        N = y0.shape[0]
        y0n = y0 / self.scale
        k = torch.randint(1, self.steps + 1, (N,), device=y0.device, generator=gen)
        a = self.abar[k].view(N, 1, 1)
        eps = torch.randn(y0n.shape, device=y0.device, generator=gen)
        yk = a.sqrt() * y0n + (1 - a).sqrt() * eps
        pred = self.denoise(yk, v, k.to(y0.dtype) / self.steps)
        return pred * self.scale, y0

    @torch.no_grad()
    def sample(self, v, gen=None):
        """Inference. v: (N, h, S) -> (N, c, S) physical. Deterministic DDIM updates from pure noise."""
        N, _, S = v.shape
        y = torch.randn(N, self.c, S, device=v.device, generator=gen)
        for i in range(self.steps, 0, -1):
            kk = torch.full((N,), i, device=v.device, dtype=v.dtype) / self.steps
            y0 = self.denoise(y, v, kk)
            if i > 1:                                                 # re-noise to the next level, DDIM style
                a_i, a_p = self.abar[i], self.abar[i - 1]
                eps = (y - a_i.sqrt() * y0) / (1 - a_i).sqrt().clamp_min(1e-6)
                y = a_p.sqrt() * y0 + (1 - a_p).sqrt() * eps
        return y0 * self.scale

    def train_pair(self, u, y0, gen=None):
        """Training forward pass. u: (B, T, S) inputs, y0: (B, T, c, S) true chunks -> (prediction, target)."""
        B, T, S = u.shape
        v, _ = self._mem(self._pre(u.reshape(B * T, S)), B, T)
        pred, tgt = self.diffusion_targets(y0.reshape(B * T, self.c, S), v, gen)
        return pred.view(B, T, self.c, S), tgt.view(B, T, self.c, S)

    def forward(self, u):
        B, T, S = u.shape
        flat = u.reshape(B * T, S)
        v, _ = self._mem(self._pre(flat), B, T)
        return self.sample(v).view(B, T, self.c, S)

    def step(self, u, state=None):
        v, state = self._mem(self._pre(u), u.shape[0], 1, state)
        return self.sample(v), state


@torch.no_grad()
def rollout_mem(model, u0, n_steps, h=None):
    """Chunked rollout of a MemFFNO1d from one true frame u0 (B, S) with empty memory. Each call predicts c frames,
    keeps the first h <= c, and feeds the last kept frame back; the memory state is carried across calls."""
    h = h or model.c
    cur, state, outs, n = u0, None, [], 0
    while n < n_steps:
        pred, state = model.step(cur, state)
        outs.append(pred[:, :h])
        cur = pred[:, h - 1]
        n += h
    return torch.cat(outs, dim=1)[:, :n_steps]


@torch.no_grad()
def rollout(model, u_init, n_steps, k, c, h=None):
    """Autoregressive chunked rollout with receding-horizon execution.
    u_init: (B, k, S) ground-truth history ending at frame t0. Returns (B, n_steps, S) = frames t0+1..t0+n.
    Each model call predicts c frames and executes (keeps) the first h <= c of them (default h = c);
    the last k kept frames form the next input."""
    h = h or c
    hist = u_init
    outs, n = [], 0
    while n < n_steps:
        pred = model(hist)[:, :h]  # (B, h, S)
        outs.append(pred)
        n += h
        hist = torch.cat([hist, pred], dim=1)[:, -k:]
    return torch.cat(outs, dim=1)[:, :n_steps]


@torch.no_grad()
def rollout_ensemble(model, u_init, n_steps, k, c, m=0.0):
    """ACT-style temporal ensembling: call the model every frame; the executed frame is the weighted mean of
    all still-valid predictions for it (from the last c calls), weight exp(-m * i) with i = 0 for the oldest."""
    hist = u_init
    pending = [[] for _ in range(n_steps + c)]  # pending[j] = predictions for output frame j, oldest first
    outs = []
    for j in range(n_steps):
        pred = model(hist)  # predictions for frames j .. j+c-1
        for i in range(c):
            pending[j + i].append(pred[:, i])
        ps = torch.stack(pending[j])  # (n_avail, B, S), oldest first
        w = torch.exp(-m * torch.arange(len(ps), dtype=ps.dtype, device=ps.device))
        frame = (w[:, None, None] * ps).sum(0) / w.sum()
        pending[j] = []
        outs.append(frame)
        hist = torch.cat([hist, frame[:, None]], dim=1)[:, -k:]
    return torch.stack(outs, dim=1)


class ResBlock1d(nn.Module):
    """GroupNorm - GELU - conv3 twice, periodic padding, with a skip connection."""

    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, cin), nn.GroupNorm(8, cout)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1, padding_mode="circular")
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, v):
        return self.skip(v) + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(v))))))


class UNet1d(nn.Module):
    """Periodic 1D U-Net with the interface of FFNO1d: (B, k, S) -> (B, c, S). Three resolutions, two residual
    blocks per stage."""

    def __init__(self, k=1, c=1, S=64, h=48, scale=1.0, residual=False, **_):
        super().__init__()
        assert S % 4 == 0
        self.k, self.c, self.residual = k, c, residual
        self.register_buffer("scale", torch.tensor(float(scale)))
        conv = lambda a, b, s=1: nn.Conv1d(a, b, 3, stride=s, padding=1, padding_mode="circular")
        self.lift = conv(k + 1, h)
        self.d1 = nn.ModuleList([ResBlock1d(h, h), ResBlock1d(h, h)])
        self.down1 = conv(h, 2 * h, 2)
        self.d2 = nn.ModuleList([ResBlock1d(2 * h, 2 * h), ResBlock1d(2 * h, 2 * h)])
        self.down2 = conv(2 * h, 4 * h, 2)
        self.mid = nn.ModuleList([ResBlock1d(4 * h, 4 * h), ResBlock1d(4 * h, 4 * h)])
        self.up2 = conv(4 * h, 2 * h)
        self.u2 = nn.ModuleList([ResBlock1d(4 * h, 2 * h), ResBlock1d(2 * h, 2 * h)])
        self.up1 = conv(2 * h, h)
        self.u1 = nn.ModuleList([ResBlock1d(2 * h, h), ResBlock1d(h, h)])
        self.proj = nn.Sequential(nn.GroupNorm(8, h), nn.GELU(), nn.Conv1d(h, c, 1))

    @staticmethod
    def _run(blocks, v):
        for b in blocks:
            v = b(v)
        return v

    def forward(self, u_hist):
        B, k, S = u_hist.shape
        x = torch.linspace(0, 1, S + 1, device=u_hist.device)[:-1].expand(B, 1, S)
        v1 = self._run(self.d1, self.lift(torch.cat([u_hist / self.scale, x], dim=1)))
        v2 = self._run(self.d2, self.down1(v1))
        v = self._run(self.mid, self.down2(v2))
        v = self._run(self.u2, torch.cat([self.up2(F.interpolate(v, scale_factor=2, mode="nearest")), v2], 1))
        v = self._run(self.u1, torch.cat([self.up1(F.interpolate(v, scale_factor=2, mode="nearest")), v1], 1))
        out = self.proj(v) * self.scale
        if self.residual:
            out = out + u_hist[:, -1:]
        return out


def build_model(arch, **kw):
    """arch: 'ffno' or 'unet'. Keyword arguments as FFNO1d; UNet1d ignores modes / n_layers / spectral_norm."""
    if arch == "unet":
        return UNet1d(k=kw["k"], c=kw["c"], S=kw["S"], h=kw["h"], scale=kw["scale"], residual=kw.get("residual", False))
    return FFNO1d(**kw)
