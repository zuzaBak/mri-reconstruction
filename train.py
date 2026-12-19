"""Train the shared unrolled backbone: --mode supervised | ssdu (| ssdu with --n_masks>1 = multi-mask).

Model selection uses a REFERENCE-FREE validation loss for ssdu (k-space loss on
held-out samples, fixed splits) and the supervised loss for supervised.
usage: python train.py --mode ssdu --R 4 --out runs/ssdu_R4
"""
import argparse, json, os, time, torch
from torch.utils.data import DataLoader
from mrrecon.data import SliceDataset
from mrrecon.unrolled import UnrolledNet
from mrrecon.losses import supervised_loss
from mrrecon.ops import center_crop
from mrrecon.selfsup import ssdu_loss, omega_2d

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["supervised", "ssdu"], required=True)
ap.add_argument("--R", type=int, required=True)
ap.add_argument("--raw", default="/scratch/zab2006/fastmri_brain/raw")
ap.add_argument("--splits", default="/scratch/zab2006/fastmri_brain/splits.json")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--rho", type=float, default=0.4)
ap.add_argument("--n_masks", type=int, default=1)
ap.add_argument("--unrolls", type=int, default=8)
ap.add_argument("--ch", type=int, default=64)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--extra", default=None, help="json with 'extra_train' list of volumes in --extra_raw (train-only)")
ap.add_argument("--extra_raw", default="/scratch/zab2006/fastmri_brain/raw_extra")
ap.add_argument("--n_train_vols", type=int, default=0, help="0 = all original train vols (default); N = contrast-balanced subset of (train + extra)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
sp = json.load(open(a.splits))
def pick_train():
    pool = [f"{a.raw}/{f}" for f in sp["train"]]
    if not a.n_train_vols: return pool
    if a.extra: pool += [f"{a.extra_raw}/{f}" for f in json.load(open(a.extra))["extra_train"]]
    by = {}
    for p in pool: by.setdefault(os.path.basename(p).split("_")[2], []).append(p)   # original (first) volumes come first per contrast
    order = [v for grp in zip(*by.values()) for v in grp] + [v for g in by.values() for v in g[min(map(len, by.values())):]]
    assert a.n_train_vols <= len(order), (a.n_train_vols, len(order))
    return order[:a.n_train_vols]
tr_files = pick_train(); print(f"{len(tr_files)} train volumes", flush=True)
tr = SliceDataset(tr_files, a.R, "equispaced", train=True)
va = SliceDataset([f"{a.raw}/{f}" for f in sp["val"]], a.R, "equispaced", train=False)
col = lambda b: b[0]
tl = DataLoader(tr, batch_size=1, shuffle=True, num_workers=a.workers, collate_fn=col)
vl = DataLoader(va, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=col)
net = UnrolledNet(n_unrolls=a.unrolls, ch=a.ch).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
print(f"{a.mode} R={a.R}: {len(tr)} train / {len(va)} val slices, {sum(p.numel() for p in net.parameters())/1e3:.0f}k params, dev={dev}", flush=True)

def step(s, gen=None):
    y, maps = s["y"].unsqueeze(0).to(dev), s["maps"].unsqueeze(0).to(dev)
    om = omega_2d(s["mask"], y.shape[-2])
    if a.mode == "ssdu":
        return ssdu_loss(net, y, maps, om, a.rho, a.n_masks, gen)
    x = net(y, maps, om.to(dev))
    tgt = s["target"].unsqueeze(0).to(dev)
    return supervised_loss(center_crop(x.abs(), *tgt.shape[-2:]), tgt)

best, log, ep0 = float("inf"), [], 0
if os.path.exists(f"{a.out}/last.pt"):                      # resume after preemption / time limit
    ck = torch.load(f"{a.out}/last.pt", map_location=dev)
    net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); best, log, ep0 = ck["best"], ck["log"], ck["epoch"] + 1
    print(f"resumed from epoch {ep0}", flush=True)
for ep in range(ep0, a.epochs):
    net.train(); t0, tot = time.time(), 0.
    for s in tl:
        loss = step(s); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    net.eval(); g = torch.Generator().manual_seed(123)      # fixed val splits every epoch
    with torch.no_grad():
        v = sum(step(s, g).item() for s in vl) / len(vl)
    log.append({"epoch": ep, "train": tot / len(tl), "val": v, "sec": time.time() - t0})
    print(log[-1], flush=True)
    if v < best:
        best = v; torch.save({"model": net.state_dict(), "args": vars(a)}, f"{a.out}/best.pt")
    json.dump(log, open(f"{a.out}/log.json", "w"))
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "best": best, "log": log, "epoch": ep}, f"{a.out}/last.pt")
