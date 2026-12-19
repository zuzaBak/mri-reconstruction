"""fastMRI-style metrics on magnitude images, plus a timing helper.

Volume-level aggregation as in the fastMRI evaluation: NMSE and PSNR over the
whole stacked volume, SSIM averaged over slices with data_range = volume max.
"""
import time, numpy as np, torch
from skimage.metrics import structural_similarity

def nmse(pred, target):
    return float(np.linalg.norm(target - pred) ** 2 / np.linalg.norm(target) ** 2)

def psnr(pred, target, data_range=None):
    dr = target.max() if data_range is None else data_range
    return float(10 * np.log10(dr ** 2 / np.mean((target - pred) ** 2)))

def ssim(pred, target, data_range=None):
    """pred/target: (S, H, W) -> mean SSIM over slices (win 7, as in fastMRI)."""
    dr = target.max() if data_range is None else data_range
    return float(np.mean([structural_similarity(t, p, data_range=dr) for p, t in zip(pred, target)]))

def volume_metrics(pred, target):
    pred, target = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    return {"nmse": nmse(pred, target), "psnr": psnr(pred, target), "ssim": ssim(pred, target)}

class Timer:
    """Wall-clock timer that synchronises CUDA so GPU work is counted."""
    def __enter__(self):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t
