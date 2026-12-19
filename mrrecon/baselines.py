"""Non-learned reference points: zero-filled and l1-wavelet CS-SENSE (FISTA)."""
import torch
from .ops import sense_adjoint, sense_forward, center_crop
from .haar import haar2, ihaar2, soft

def crop_out(x, target):
    return center_crop(x.abs(), *target.shape[-2:])

def zero_filled(s):
    """|A^H y| (SENSE-combined zero-filled image), cropped to the target size."""
    return crop_out(sense_adjoint(s["y"], s["maps"], s["mask"]), s["target"])

def cs_sense(s, lam=1e-3, iters=100, levels=3, shift=True, device=None):
    """min_x 0.5||Ax-y||^2 + lam||Psi x||_1, Psi = orthonormal Haar (detail bands
    only), FISTA with step 1 (||A||<=1). `shift` = random circular shifts inside
    the prox (cycle spinning) to suppress Haar blocking. lam is relative to the
    normalised data (max|A^H y| = 1); sweep it on validation."""
    y, maps, mask = s["y"], s["maps"], s["mask"]
    if device: y, maps, mask = y.to(device), maps.to(device), mask.to(device)
    H, W = maps.shape[-2:]
    def prox(x, t):
        dx, dy = (torch.randint(0, 8, (2,)).tolist() if shift else (0, 0))
        xs = torch.roll(x, (dx, dy), (-2, -1))
        c = torch.view_as_real(xs).movedim(-1, 0)           # (2,H,W)
        w = haar2(c, levels)
        ll = w[..., : -(-H // 2 ** levels), : -(-W // 2 ** levels)].clone()
        w = soft(w, t)
        w[..., : ll.shape[-2], : ll.shape[-1]] = ll         # keep approximation band
        r = ihaar2(w, levels, size=(H, W))
        return torch.roll(torch.view_as_complex(r.movedim(0, -1).contiguous()), (-dx, -dy), (-2, -1))
    x = sense_adjoint(y, maps, mask); z, tk = x.clone(), 1.0
    for _ in range(iters):
        g = sense_adjoint(sense_forward(z, maps, mask) - y, maps, mask)
        xn = prox(z - g, lam)
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2
        z = xn + (tk - 1) / tn * (xn - x); x, tk = xn, tn
    return crop_out(x, s["target"]).cpu()
