import torch, torch.nn.functional as F

def ssim_loss(pred, target, data_range, win=7, k1=0.01, k2=0.03):
    """1 - SSIM (uniform window, as fastMRI). pred/target: (B,H,W) real."""
    p, t = pred.unsqueeze(1), target.unsqueeze(1)
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    w = torch.ones(1, 1, win, win, device=p.device) / win ** 2
    mu_p, mu_t = F.conv2d(p, w), F.conv2d(t, w)
    n = win ** 2; cov_norm = n / (n - 1)
    s_p = cov_norm * (F.conv2d(p * p, w) - mu_p ** 2)
    s_t = cov_norm * (F.conv2d(t * t, w) - mu_t ** 2)
    s_pt = cov_norm * (F.conv2d(p * t, w) - mu_p * mu_t)
    S = ((2 * mu_p * mu_t + c1) * (2 * s_pt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (s_p + s_t + c2))
    return 1 - S.mean()

def supervised_loss(pred_img, target, w_ssim=1.0):
    """L1 + w*(1-SSIM) on magnitude images (B,H,W)."""
    dr = target.amax((-2, -1), keepdim=True).mean()
    return F.l1_loss(pred_img, target) + w_ssim * ssim_loss(pred_img, target, dr)

def kspace_loss(pred_k, y, mask):
    """SSDU/ZS-SSL normalised L1-L2 loss on the held-out samples (mask = Lambda)."""
    d, r = torch.view_as_real(pred_k * mask), torch.view_as_real(y * mask)
    diff = d - r
    return diff.norm() / r.norm().clamp_min(1e-12) + diff.abs().sum() / r.abs().sum().clamp_min(1e-12)
