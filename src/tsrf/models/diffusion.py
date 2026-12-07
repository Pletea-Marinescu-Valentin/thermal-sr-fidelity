"""Conditional residual diffusion super-resolver (reviewer request R2.8).

A compact SR3/SRDiff-style model, built to sit in the same frame as the other
methods: it generates the residual over the same bicubic base, in the same
globally normalized signal, so that the only thing that differs from the
regressors and the GAN is how the residual is produced (sampled from a learned
conditional distribution rather than regressed or adversarially sharpened).

* Denoiser: a U-Net on [x_t, bicubic(LR)] with a sinusoidal timestep embedding
  and scale-shift conditioning in every residual block. No attention, so that
  full 640 x 512 frames can be sampled on an 8 GB GPU.
* Target: x0 = (HR - bicubic(LR)) / RES_SCALE, rescaled so that the residual
  has roughly unit spread (the raw residual is ~1e-3 in normalized units).
* Parameterization: v-prediction with a cosine noise schedule (T = 1000).
* Sampling: deterministic DDIM (eta = 0) with 50 steps from a per-frame
  seeded initial noise, so every reported number is reproducible.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import interpolated_base, zero_init

T_STEPS = 1000


def cosine_alpha_bar(t, s=0.008):
    """Continuous alpha_bar(t), t in [0, 1] (Nichol & Dhariwal)."""
    return torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2 / math.cos(s / (1 + s) * math.pi / 2) ** 2


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, cin // 4), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, 2 * cout)
        self.n2 = nn.GroupNorm(min(32, cout // 4), cout)
        self.c2 = zero_init(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class DiffusionUNet(nn.Module):
    def __init__(self, ch=64, mults=(1, 2, 4), blocks=2):
        super().__init__()
        tdim = ch * 4
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(2, ch, 3, padding=1)
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        chans, c = [ch], ch
        for i, m in enumerate(mults):
            stage = nn.ModuleList()
            for _ in range(blocks):
                stage.append(ResBlock(c, ch * m, tdim))
                c = ch * m
                chans.append(c)
            self.down.append(stage)
            if i < len(mults) - 1:
                self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                chans.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, tdim), ResBlock(c, c, tdim)])
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            stage = nn.ModuleList()
            for _ in range(blocks + 1):
                stage.append(ResBlock(c + chans.pop(), ch * m, tdim))
                c = ch * m
            self.up.append(stage)
            if i > 0:
                self.upsample.append(nn.Conv2d(c, c, 3, padding=1))
        self.out = nn.Sequential(nn.GroupNorm(min(32, c // 4), c), nn.SiLU(),
                                 zero_init(nn.Conv2d(c, 1, 3, padding=1)))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x_t, cond, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.inp(torch.cat([x_t, cond], dim=1))
        hs = [h]
        for i, stage in enumerate(self.down):
            for blk in stage:
                h = blk(h, temb)
                hs.append(h)
            if i < len(self.downsample):
                h = self.downsample[i](h)
                hs.append(h)
        for blk in self.mid:
            h = blk(h, temb)
        for i, stage in enumerate(self.up):
            for blk in stage:
                h = blk(torch.cat([h, hs.pop()], dim=1), temb)
            if i < len(self.upsample):
                h = self.upsample[i](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)


class ResidualDiffusionSR(nn.Module):
    """Wraps the denoiser with the forward process, the loss and the sampler."""

    def __init__(self, scale=4, res_scale=0.002, ch=64, mults=(1, 2, 4), blocks=2):
        super().__init__()
        self.scale = scale
        self.register_buffer("res_scale", torch.tensor(float(res_scale)))
        self.net = DiffusionUNet(ch, mults, blocks)
        self.pad_to = 2 ** (len(mults) - 1)

    @property
    def n_params(self):
        return self.net.n_params

    def _cond(self, lr):
        base = interpolated_base(lr, self.scale)
        return base, (base - 0.5) * 2.0

    def loss(self, lr, hr):
        base, cond = self._cond(lr)
        x0 = (hr - base) / self.res_scale
        t = torch.rand(x0.shape[0], device=x0.device)
        ab = cosine_alpha_bar(t)[:, None, None, None]
        noise = torch.randn_like(x0)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        v = ab.sqrt() * noise - (1 - ab).sqrt() * x0
        v_hat = self.net(x_t, cond, t * T_STEPS)
        return F.mse_loss(v_hat.float(), v.float())

    @torch.no_grad()
    def sample(self, lr, steps=50, generator=None):
        base, cond = self._cond(lr)
        h, w = base.shape[-2:]
        ph, pw = (-h) % self.pad_to, (-w) % self.pad_to
        cond_p = F.pad(cond, (0, pw, 0, ph), mode="reflect")
        x = torch.randn(cond_p.shape, device=lr.device, generator=generator)
        ts = torch.linspace(1.0, 0.0, steps + 1, device=lr.device)
        for i in range(steps):
            t, s = ts[i], ts[i + 1]
            ab_t, ab_s = cosine_alpha_bar(t), cosine_alpha_bar(s)
            v = self.net(x, cond_p, torch.full((x.shape[0],), float(t) * T_STEPS,
                                                device=x.device)).float()
            x0 = ab_t.sqrt() * x - (1 - ab_t).sqrt() * v
            eps = (1 - ab_t).sqrt() * x + ab_t.sqrt() * v
            x = ab_s.sqrt() * x0 + (1 - ab_s).sqrt() * eps
        x = x[..., :h, :w]
        return base + x * self.res_scale
