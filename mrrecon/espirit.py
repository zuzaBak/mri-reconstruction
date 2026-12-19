"""Coil compression + ESPIRiT sensitivity maps (Uecker et al. 2014), pure torch.

Calibration comes from the fully-sampled centre of the *undersampled* k-space,
so maps never use data the reconstruction would not have at scan time.
"""
import torch
from .ops import ifft2c

def calib_region(kspace, a, b, calib_h=32):
    """Centre block: all coils, `calib_h` readout rows x columns [a:b)."""
    C, H, W = kspace.shape
    h0 = (H - calib_h) // 2
    return kspace[:, h0:h0 + calib_h, a:b]

def coil_compress(kspace, calib, n_virtual):
    """SVD coil compression from the calibration block. Returns (k_compressed, U)
    with U (C, n_virtual): k_virtual = U^H k. Virtual coil 0 carries most energy."""
    C = kspace.shape[0]
    if n_virtual >= C:
        return kspace, torch.eye(C, dtype=kspace.dtype, device=kspace.device)
    M = calib.reshape(C, -1)                       # (C, Npts)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    P = U[:, :n_virtual]                           # (C, nv)
    return torch.einsum("cv,chw->vhw", P.conj(), kspace), P

def espirit_maps(calib, shape, kernel=5, thresh=0.02, crop=0.9, iters=20):
    """calib: (C, Hc, Wc) fully-sampled k-space block; shape=(H, W) image size.
    Returns unit-norm maps (C, H, W) (zero where object is absent)."""
    C, Hc, Wc = calib.shape
    k = min(kernel, Hc, Wc)
    # patch matrix: rows = k x k x C neighbourhoods
    patches = calib.unfold(1, k, 1).unfold(2, k, 1)        # (C, nh, nw, k, k)
    A = patches.permute(1, 2, 0, 3, 4).reshape(-1, C * k * k)
    _, S, Vh = torch.linalg.svd(A, full_matrices=False)
    keep = S > thresh * S[0]
    V = Vh[keep].reshape(-1, C, k, k)                       # rows of Vh span the patch space (no conj)
    H, W = shape
    G = torch.zeros(H * W, C, C, dtype=calib.dtype, device=calib.device)
    t, l = H // 2 - k // 2, W // 2 - k // 2
    for i in range(0, V.shape[0], 16):                       # chunk kernels to bound memory
        v = V[i:i + 16]
        pad = torch.zeros(v.shape[0], C, H, W, dtype=calib.dtype, device=calib.device)
        pad[..., t:t + k, l:l + k] = v
        # image-domain kernels with the SAME centred inverse FFT as the data (matches sigpy);
        # x sqrt(HW) undoes the orthonormal scaling so the object eigenvalue is ~1 after /k^2
        w = (ifft2c(pad) * (H * W) ** 0.5).permute(2, 3, 1, 0).reshape(H * W, C, -1)
        G += w @ w.conj().transpose(1, 2)
    G /= k * k                                               # per-pixel covariance, eigenvalue ~1 inside object
    s = torch.ones(H * W, C, 1, dtype=calib.dtype, device=calib.device) / C ** 0.5
    for _ in range(iters):
        s = G @ s
        s = s / s.norm(dim=1, keepdim=True).clamp_min(1e-12)
    lam = (s.conj().transpose(1, 2) @ (G @ s)).real.reshape(H, W)
    maps = s.squeeze(-1).reshape(H, W, C).permute(2, 0, 1)
    ph = maps[0].conj() / maps[0].abs().clamp_min(1e-9)     # fix phase on dominant virtual coil
    maps = maps * ph
    return maps * (lam > crop).to(maps.dtype)
