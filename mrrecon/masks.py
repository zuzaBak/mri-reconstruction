"""Cartesian undersampling masks along the phase-encode (last) axis.

Returned masks are float tensors of shape (W,), 1 = acquired. Readout (H) is
fully sampled. fastMRI convention: a fully-sampled centre (ACS) band is always
kept; R=4 -> 8% centre, R=8 -> 4% centre.
"""
import numpy as np, torch

CENTER_FRACTION = {4: 0.08, 8: 0.04}

def acs_lines(W, R, center_fraction=None):
    cf = CENTER_FRACTION[R] if center_fraction is None else center_fraction
    return int(round(W * cf))

def _acs_slice(W, n):
    pad = (W - n + 1) // 2
    return pad, pad + n

def equispaced_mask(W, R, seed=None, center_fraction=None):
    """fastMRI EquispacedMaskFunc: every R-th line (random offset) + ACS band."""
    rng = np.random.default_rng(seed)
    n = acs_lines(W, R, center_fraction)
    a, b = _acs_slice(W, n)
    mask = np.zeros(W, np.float32)
    mask[a:b] = 1
    # outer-line spacing chosen so total acceleration is ~R
    adjusted = (R * (n - W)) / (n * R - W)
    off = rng.uniform(0, adjusted)
    idx = np.round(np.arange(off, W - 1e-6, adjusted)).astype(int)
    mask[idx[idx < W]] = 1
    return torch.from_numpy(mask)

def random_mask(W, R, seed=None, center_fraction=None):
    """Bernoulli random lines + ACS band, total fraction ~1/R (the 'unseen' mask)."""
    rng = np.random.default_rng(seed)
    n = acs_lines(W, R, center_fraction)
    a, b = _acs_slice(W, n)
    need = int(round(W / R)) - n                      # exact line budget -> exact R
    outer = np.r_[0:a, b:W]
    mask = np.zeros(W, np.float32)
    mask[rng.choice(outer, size=need, replace=False)] = 1
    mask[a:b] = 1
    return torch.from_numpy(mask)

def gaussian_mask(W, R, seed=None, center_fraction=None, sigma_frac=0.2):
    """Variable-density lines (Gaussian around centre) + ACS band, fraction ~1/R."""
    rng = np.random.default_rng(seed)
    n = acs_lines(W, R, center_fraction)
    a, b = _acs_slice(W, n)
    mask = np.zeros(W, np.float32); mask[a:b] = 1
    need = int(round(W / R)) - n
    x = np.arange(W) - (W - 1) / 2
    p = np.exp(-0.5 * (x / (sigma_frac * W)) ** 2); p[a:b] = 0; p /= p.sum()
    if need > 0:
        mask[rng.choice(W, size=need, replace=False, p=p)] = 1
    return torch.from_numpy(mask)

MASK_FNS = {"equispaced": equispaced_mask, "random": random_mask, "gaussian": gaussian_mask}

def make_mask(kind, W, R, seed=None):
    return MASK_FNS[kind](W, R, seed=seed)

def acs_band(mask_1d, R):
    """(start, stop) of the fully-sampled centre band for this mask."""
    W = mask_1d.shape[-1]
    a, b = _acs_slice(W, acs_lines(W, R))
    return a, b
