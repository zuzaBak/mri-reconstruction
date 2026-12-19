"""Evaluation harness: methods x acceleration x mask x volumes -> CSV.
Methods: zf | cs | ckpt:<path> (trained unrolled net) | zs (zero-shot, one fit per volume).
Reports NMSE/PSNR/SSIM (volume level) and wall-clock reconstruction seconds per volume
(data prep / ESPIRiT time reported separately as prep_seconds).
usage: python evaluate.py --methods zf cs ckpt:runs/ssdu_R4/best.pt --R 4 --split test_id --out results.csv
"""
import argparse, csv, json, os, torch
from mrrecon import baselines, selfsup
from mrrecon.data import load_volume, contrast_of
from mrrecon.metrics import volume_metrics, Timer
from mrrecon.ops import center_crop
from mrrecon.unrolled import UnrolledNet

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", required=True)
ap.add_argument("--R", type=int, nargs="+", default=[4, 8])
ap.add_argument("--mask", default="equispaced")
ap.add_argument("--split", default="test_id")          # test_id | test_shift | val
ap.add_argument("--raw", default="/scratch/zab2006/fastmri_brain/raw")
ap.add_argument("--splits", default="/scratch/zab2006/fastmri_brain/splits.json")
ap.add_argument("--cs_lam", type=float, default=1e-3)
ap.add_argument("--cs_iters", type=int, default=100)
ap.add_argument("--zs_epochs", type=int, default=100)
ap.add_argument("--skip_edges", type=int, default=2)   # drop N edge slices per end (matches training)
ap.add_argument("--max_vols", type=int, default=None)
ap.add_argument("--vol_idx", type=int, nargs="+", default=None)   # run only these volume indices of the split (parallel shards)
ap.add_argument("--warmup", action="store_true")   # untimed pass of every method on the first volume (timing protocol)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
files = json.load(open(a.splits))[a.split][:a.max_vols]
if a.vol_idx is not None: files = [files[i] for i in a.vol_idx]
extra = {}
ckpts = {}

def run(method, vol):
    tgt = torch.stack([s["target"] for s in vol])
    if method == "zf":
        with Timer() as t: out = torch.stack([baselines.zero_filled(s) for s in vol])
    elif method == "cs":
        with Timer() as t: out = torch.stack([baselines.cs_sense(s, a.cs_lam, a.cs_iters, device=dev) for s in vol])
    elif method.startswith("ckpt:"):
        p = method[5:]
        if p not in ckpts:
            c = torch.load(p, map_location=dev); n = UnrolledNet(n_unrolls=c["args"]["unrolls"], ch=c["args"]["ch"]).to(dev)
            n.load_state_dict(c["model"]); ckpts[p] = n.eval()
        with Timer() as t:
            out = torch.stack([center_crop(selfsup.reconstruct(ckpts[p], s, dev).abs(), *s["target"].shape).cpu() for s in vol])
    elif method == "zs":
        with Timer() as t:
            m, info = selfsup.fit_zero_shot(vol, dev=dev, max_epochs=a.zs_epochs)
            out = torch.stack([center_crop(selfsup.reconstruct(m, s, dev).abs(), *s["target"].shape).cpu() for s in vol])
        extra.update(zs_epochs_run=info["epochs"], zs_fit_seconds=info["fit_seconds"])
    return out.numpy(), tgt.numpy(), t.seconds

if a.warmup:                                           # CUDA init / cudnn autotune / allocator warm-up, not timed
    for R in a.R[:1]:
        v0 = load_volume(f"{a.raw}/{files[0]}", R, a.mask, skip_edges=a.skip_edges)[:2]
        for m in a.methods:
            if m != "zs": run(m, v0)
    extra.clear()
rows = []
for R in a.R:
    for f in files:
        with Timer() as tp: vol = load_volume(f"{a.raw}/{f}", R, a.mask, skip_edges=a.skip_edges)
        for m in a.methods:
            extra.clear(); pred, tgt, sec = run(m, vol)
            r = {"method": m, "R": R, "mask": a.mask, "split": a.split, "file": f, "contrast": contrast_of(f),
                 **volume_metrics(pred, tgt), "recon_seconds": sec, "prep_seconds": tp.seconds, "slices": len(vol), **extra}
            rows.append(r); print(r, flush=True)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval=""); w.writeheader(); w.writerows(rows)
