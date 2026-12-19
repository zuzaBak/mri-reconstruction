"""Centered orthonormal FFT and the multi-coil SENSE operator A = M F S.

Conventions: complex64 tensors. Image/k-space are (..., H, W); coils on dim -3.
Undersampling mask is broadcastable to (..., H, W) (a 1-D phase-encode mask of
shape (W,) is fine). With unit-norm sensitivity maps ||A||_2 <= 1.
"""
import torch

def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))

def ifft2c(k):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))

def sense_forward(x, maps, mask=None):
    """x: (..., H, W) image -> (..., C, H, W) masked k-space."""
    k = fft2c(maps * x.unsqueeze(-3))
    return k if mask is None else k * mask

def sense_adjoint(k, maps, mask=None):
    """k: (..., C, H, W) -> (..., H, W) coil-combined image."""
    if mask is not None:
        k = k * mask
    return (maps.conj() * ifft2c(k)).sum(-3)

def sense_normal(x, maps, mask):
    return sense_adjoint(sense_forward(x, maps, mask), maps, mask)

def rss(k):
    """Root-sum-of-squares of coil images from (..., C, H, W) k-space -> real (..., H, W)."""
    return ifft2c(k).abs().pow(2).sum(-3).sqrt()

def center_crop(x, h, w):
    H, W = x.shape[-2:]
    t, l = (H - h) // 2, (W - w) // 2
    return x[..., t:t + h, l:l + w]
