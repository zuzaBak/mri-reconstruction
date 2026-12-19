"""Orthonormal multi-level 2-D Haar transform in Mallat layout (any leading dims)."""
import torch

def _pad_to(x, m):
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    return torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x

def haar2(x, levels=3):
    h, w = x.shape[-2:]
    x = _pad_to(x, 2 ** levels).clone()
    H, W = x.shape[-2:]
    for _ in range(levels):
        blk = x[..., :H, :W]
        a, b, c, d = blk[..., 0::2, 0::2], blk[..., 0::2, 1::2], blk[..., 1::2, 0::2], blk[..., 1::2, 1::2]
        H2, W2 = H // 2, W // 2
        ll, lh, hl, hh = (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2  # all before writing (views alias x)
        x[..., :H2, :W2], x[..., :H2, W2:W], x[..., H2:H, :W2], x[..., H2:H, W2:W] = ll, lh, hl, hh
        H, W = H2, W2
    return x

def ihaar2(c, levels=3, size=None):
    x = c.clone()
    Hf, Wf = x.shape[-2:]
    for l in range(levels - 1, -1, -1):
        H, W = Hf >> l, Wf >> l
        H2, W2 = H // 2, W // 2
        ll, lh, hl, hh = x[..., :H2, :W2], x[..., :H2, W2:W], x[..., H2:H, :W2], x[..., H2:H, W2:W]
        out = torch.empty_like(x[..., :H, :W])
        out[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
        out[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2
        out[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2
        out[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
        x[..., :H, :W] = out
    return x if size is None else x[..., :size[0], :size[1]]

def soft(x, t):
    return torch.sign(x) * torch.relu(x.abs() - t)
