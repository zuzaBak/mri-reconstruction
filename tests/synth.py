"""Synthetic multi-coil data with KNOWN smooth sensitivity maps (no dataset needed)."""
import math, torch
from mrrecon.ops import fft2c

def phantom(H=96, W=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    img = ((xx / .8) ** 2 + (yy / .9) ** 2 < 1).float()
    for _ in range(8):
        cx, cy, r, v = (torch.rand(4, generator=g) * torch.tensor([1.2, 1.2, .25, 1.]) - torch.tensor([.6, .6, 0, 0]))
        img = img + v * (((xx - cx) ** 2 + (yy - cy) ** 2) < (abs(r) + .05) ** 2).float() * (img > 0)
    ph = torch.exp(1j * 0.5 * torch.sin(3 * xx) * torch.cos(2 * yy))
    return img.clamp(0) * ph

def true_maps(C=8, H=96, W=96):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    maps = []
    for c in range(C):
        a = 2 * math.pi * c / C
        cx, cy = 1.3 * math.cos(a), 1.3 * math.sin(a)
        mag = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 2.5)
        maps.append(mag * torch.exp(1j * (a + 0.8 * (xx * math.cos(a) + yy * math.sin(a)))))
    m = torch.stack(maps).to(torch.complex64)
    return m / m.abs().pow(2).sum(0, keepdim=True).sqrt()      # unit-norm per pixel

def make_kspace(C=8, H=96, W=96, seed=0, noise=0.0):
    x, S = phantom(H, W, seed).to(torch.complex64), true_maps(C, H, W)
    k = fft2c(S * x)
    return k + noise * torch.randn_like(k.real) .to(torch.complex64) if noise else k, x, S
