"""Self-supervised splitting (SSDU, multi-mask SSDU) and zero-shot (ZS-SSL) fitting."""
import copy, time, torch
from .ops import sense_forward
from .losses import kspace_loss
from .unrolled import UnrolledNet

def omega_2d(mask_1d, H):
    """Acquired set as a (H,W) 0/1 grid (readout fully sampled on acquired lines)."""
    return mask_1d.reshape(1, -1).expand(H, -1).clone()

def _centre_block(H, W, size=5):
    m = torch.zeros(H, W, dtype=torch.bool)
    m[H // 2 - size // 2:H // 2 + size // 2 + 1, W // 2 - size // 2:W // 2 + size // 2 + 1] = True
    return m

def split_mask(omega, rho=0.4, gen=None):
    """SSDU split of acquired points: Lambda = random rho fraction of Omega
    (never the 5x5 k-space centre), Theta = Omega \\ Lambda."""
    cand = (omega > 0) & ~_centre_block(*omega.shape)
    idx = cand.flatten().nonzero().squeeze(1)
    n = int(round(rho * int((omega > 0).sum())))
    pick = idx[torch.randperm(len(idx), generator=gen)[:n]]
    lam = torch.zeros(omega.numel()); lam[pick] = 1
    lam = lam.reshape(omega.shape)
    return omega - lam, lam

def ssdu_loss(model, y, maps, omega, rho=0.4, n_masks=1, gen=None):
    """Self-supervised loss for one slice (batch of 1). n_masks>1 = multi-mask SSDU.
    Network sees Theta only; loss on the held-out measured samples Lambda only."""
    tot = 0.
    for _ in range(n_masks):
        th, lam = split_mask(omega, rho, gen)
        th, lam = th.to(y.device), lam.to(y.device)
        xh = model(y * th, maps, th)
        tot = tot + kspace_loss(sense_forward(xh, maps), y, lam)
    return tot / n_masks

def _batch(s, dev):
    return s["y"].unsqueeze(0).to(dev), s["maps"].unsqueeze(0).to(dev), s["mask"], s["shape"][0]

@torch.no_grad()
def reconstruct(model, s, dev):
    y, maps, mask, H = _batch(s, dev)
    om = omega_2d(mask, H).to(dev)
    return model(y, maps, om).squeeze(0)

def fit_zero_shot(slices, dev="cpu", K=10, rho=0.4, val_frac=0.2, max_epochs=100,
                  patience=20, lr=1e-3, model_kw=None, seed=0, log=None, on_epoch=None):
    """Zero-shot self-supervised learning (Yaman et al. 2021) on ONE scan.
    Acquired points are split 3 ways per slice: validation Gamma (val_frac of
    Omega), and the rest Omega\\Gamma into K random (Theta_k, Lambda_k) training
    pairs. A fresh network is trained from scratch on the scan's own samples;
    stopping is decided by the loss on Gamma. Returns (model_at_best_val, info)."""
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    model = UnrolledNet(**(model_kw or {})).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = []
    for s in slices:
        y, maps, mask, H = _batch(s, dev)
        om = omega_2d(mask, H)
        rest, gam = split_mask(om, val_frac, g)
        pairs = [tuple(m.to(dev) for m in split_mask(rest, rho, g)) for _ in range(K)]
        data.append((y, maps, rest.to(dev), gam.to(dev), pairs))
    best, best_state, bad, hist, t0 = float("inf"), None, 0, [], time.perf_counter()
    for ep in range(max_epochs):
        model.train(); tl = 0.
        for y, maps, rest, gam, pairs in data:
            th, lam = pairs[int(torch.randint(K, (1,), generator=g))]
            loss = kspace_loss(sense_forward(model(y * th, maps, th), maps), y, lam)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        model.eval()
        with torch.no_grad():
            vl = sum(kspace_loss(sense_forward(model(y * rest, maps, rest), maps), y, gam).item()
                     for y, maps, rest, gam, _ in data)
        hist.append((tl / len(data), vl / len(data)))
        if log: log(ep, *hist[-1])
        if on_epoch: on_epoch(ep, model)       # e.g. snapshot a reconstruction for visualisation
        if vl < best: best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    return model, {"epochs": len(hist), "best_val": best / len(data), "history": hist,
                   "fit_seconds": time.perf_counter() - t0}
