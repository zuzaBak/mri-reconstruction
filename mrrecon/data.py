"""fastMRI brain multi-coil loading, slice preprocessing and splits.

Per slice: crop readout to 320 (fully sampled axis, done in the hybrid domain),
retrospectively undersample, SVD coil-compress to `n_virtual` coils, ESPIRiT
maps from the undersampled ACS band, normalise by max|A^H y|. The target is the
RSS image of the *fully sampled* data, centre-cropped to 320x320.
"""
import hashlib, json, os, re
import h5py, numpy as np, torch
from .ops import fft2c, ifft2c, rss, center_crop, sense_adjoint
from .masks import make_mask, acs_band
from .espirit import calib_region, coil_compress, espirit_maps

def contrast_of(path):
    m = re.match(r"file_brain_(AX[A-Z0-9]+?)_\d+_", os.path.basename(path))
    return m.group(1) if m else None

def _seed(name, R, extra=""):
    return int(hashlib.md5(f"{name}|{R}|{extra}".encode()).hexdigest()[:8], 16)

def crop_readout(k, n=320):
    """(C,H,W) k-space: IFFT along readout (H), centre-crop to n, FFT back."""
    x = torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(k, dim=-2), dim=-2, norm="ortho"), dim=-2)
    H = x.shape[-2]
    t = (H - n) // 2
    x = x[..., t:t + n, :]
    return torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(x, dim=-2), dim=-2, norm="ortho"), dim=-2)

def prepare_slice(kspace, R, mask, n_virtual=8, crop=320, calib_h=32):
    """kspace: (C,H,W) complex fully sampled; mask: (W,) float. Returns dict of tensors."""
    k = crop_readout(torch.as_tensor(kspace, dtype=torch.complex64), crop)
    C, H, W = k.shape
    target = center_crop(rss(k), crop, min(crop, W))
    ky = k * mask
    a, b = acs_band(mask, R)
    calib = calib_region(ky, a, b, calib_h)
    ky_c, P = coil_compress(ky, calib, n_virtual)
    calib_c = torch.einsum("cv,chw->vhw", P.conj(), calib) if P.shape[1] < C else calib
    maps = espirit_maps(calib_c, (H, W))
    scale = sense_adjoint(ky_c, maps, mask).abs().max().clamp_min(1e-12)
    return {"y": ky_c / scale, "maps": maps, "mask": mask, "target": target / scale,
            "scale": scale, "acs": (a, b), "shape": (H, W)}

def load_volume(path, R, mask_kind="equispaced", slices=None, skip_edges=2, **kw):
    """Slices of one volume with ONE mask for the volume (deterministic per
    file/R/kind), as in a real scan. By default the `skip_edges` outermost slices
    at each end are dropped (same rule as SliceDataset, i.e. the slice range the
    models are trained on): they are almost pure noise and make SENSE ill-conditioned."""
    with h5py.File(path, "r") as f:
        ks = f["kspace"]
        n = ks.shape[0]
        if slices is not None: idx = slices
        elif skip_edges and n > 2 * skip_edges: idx = range(skip_edges, n - skip_edges)
        else: idx = range(n)
        W = ks.shape[-1]
        mask = make_mask(mask_kind, W, R, seed=_seed(os.path.basename(path), R, mask_kind))
        return [prepare_slice(ks[i], R, mask, **kw) for i in idx]

class SliceDataset(torch.utils.data.Dataset):
    """Training dataset: one (volume, slice) per item, fresh random mask each call
    when train=True. Use batch_size=1 (matrix sizes vary between volumes)."""
    def __init__(self, files, R, mask_kind="equispaced", train=True, skip_edges=2, **kw):
        self.files, self.R, self.kind, self.train, self.kw = list(files), R, mask_kind, train, kw
        self.index = []
        for p in self.files:
            with h5py.File(p, "r") as f:
                n = f["kspace"].shape[0]
            self.index += [(p, i) for i in range(skip_edges, n - skip_edges)] if n > 2 * skip_edges else [(p, i) for i in range(n)]
    def __len__(self): return len(self.index)
    def __getitem__(self, j):
        p, i = self.index[j]
        with h5py.File(p, "r") as f:
            k = f["kspace"][i]
            W = k.shape[-1]
        seed = None if self.train else _seed(os.path.basename(p), self.R, self.kind)
        mask = make_mask(self.kind, W, self.R, seed=seed)
        s = prepare_slice(k, self.R, mask, **self.kw)
        s["file"], s["slice"] = os.path.basename(p), i
        return s

def make_splits(raw_dir, out_json, holdout="AXFLAIR", n_train=15, n_val=4, n_test_id=3, seed=0):
    """30/8/12 split: for each in-distribution contrast 15 train / 4 val / 3 test;
    ALL `holdout` volumes go to the frozen test set only (shift experiment)."""
    rng = np.random.default_rng(seed)
    files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".h5"))
    by = {}
    for f in files:
        by.setdefault(contrast_of(f), []).append(f)
    sp = {"train": [], "val": [], "test_id": [], "test_shift": by.get(holdout, [])}
    for c, fl in by.items():
        if c == holdout: continue
        fl = list(rng.permutation(fl))
        sp["train"] += fl[:n_train]; sp["val"] += fl[n_train:n_train + n_val]
        sp["test_id"] += fl[n_train + n_val:n_train + n_val + n_test_id]
    json.dump(sp, open(out_json, "w"), indent=1)
    return {k: len(v) for k, v in sp.items()}
