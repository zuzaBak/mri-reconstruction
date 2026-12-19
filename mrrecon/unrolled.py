"""Shared unrolled backbone (MoDL / ZS-SSL style) used by ALL learned arms.

x_{t+1} = argmin_x ||A_dc x - y||^2 + mu ||x - D_theta(x_t)||^2   (CG, differentiable)

A_dc uses the mask passed to forward(): the full acquired mask at inference, the
Theta subset for SSDU / zero-shot training. Sensitivity maps are fixed (ESPIRiT).
Batch layout: y (B,C,H,W) complex, maps (B,C,H,W), mask broadcastable (B,1,H,W)/(W,).
"""
import torch, torch.nn as nn
from .ops import sense_forward, sense_adjoint, sense_normal

class CNNReg(nn.Module):
    """Residual CNN denoiser on (real, imag) channels."""
    def __init__(self, ch=64, depth=5):
        super().__init__()
        L = [nn.Conv2d(2, ch, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            L += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True)]
        L += [nn.Conv2d(ch, 2, 3, padding=1)]
        self.net = nn.Sequential(*L)
    def forward(self, x):                                   # x complex (B,H,W)
        v = torch.view_as_real(x).permute(0, 3, 1, 2)
        v = v + self.net(v)
        return torch.view_as_complex(v.permute(0, 2, 3, 1).contiguous())

def cg_solve(normal_op, rhs, x0, iters):
    """Solve Nx = rhs for Hermitian PD N (complex, batched); fixed iterations."""
    x, r = x0, rhs - normal_op(x0)
    p, rs = r, (r.conj() * r).real.sum((-2, -1), keepdim=True)
    for _ in range(iters):
        Ap = normal_op(p)
        a = rs / (p.conj() * Ap).real.sum((-2, -1), keepdim=True).clamp_min(1e-20)
        x, r = x + a * p, r - a * Ap
        rn = (r.conj() * r).real.sum((-2, -1), keepdim=True)
        p, rs = r + rn / rs.clamp_min(1e-20) * p, rn
    return x

class UnrolledNet(nn.Module):
    def __init__(self, n_unrolls=8, ch=64, depth=5, cg_iters=6, mu_init=0.05, share=True):
        super().__init__()
        self.T, self.cg = n_unrolls, cg_iters
        self.regs = nn.ModuleList([CNNReg(ch, depth) for _ in range(1 if share else n_unrolls)])
        self.log_mu = nn.Parameter(torch.full((1 if share else n_unrolls,), float(torch.log(torch.tensor(mu_init)))))
    def forward(self, y, maps, mask):
        x = sense_adjoint(y, maps, mask)
        rhs0 = x
        for t in range(self.T):
            i = t if len(self.regs) > 1 else 0
            mu = self.log_mu[i].exp()
            z = self.regs[i](x)
            x = cg_solve(lambda v: sense_normal(v, maps, mask) + mu * v, rhs0 + mu * z, x, self.cg)
        return x
