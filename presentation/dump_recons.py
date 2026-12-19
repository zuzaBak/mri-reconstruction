"""Dump real data + reconstructions of ONE test volume for the presentation visuals (rendered by make_visuals.py).
stage main: k-space, maps, masks, SSDU splits, recons of every method for all slices, unrolled-iteration traces.  (CPU ok)
stage zs:   zero-shot fit with reconstruction snapshots during optimisation.                                      (GPU)
usage: $PY presentation/dump_recons.py --tag t2 --file file_brain_AXT2_205_2050244.h5 --split test_id --stage main
"""
import argparse, os, json, numpy as np, torch, h5py
from mrrecon import baselines, selfsup
from mrrecon.data import load_volume, crop_readout
from mrrecon.ops import center_crop, sense_adjoint, sense_normal
from mrrecon.unrolled import UnrolledNet, cg_solve

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--file", required=True)
ap.add_argument("--stage", choices=["main", "zs"], default="main")
ap.add_argument("--R", type=int, nargs="+", default=[4, 8])
ap.add_argument("--raw", default="/scratch/zab2006/fastmri_brain/raw")
ap.add_argument("--out", default="presentation/data")
ap.add_argument("--snap_every", type=int, default=2)
ap.add_argument("--zs_epochs", type=int, default=100)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
path = f"{a.raw}/{a.file}"; os.makedirs(a.out, exist_ok=True)
CKPT = {"sup": "runs/supervised_R{R}/best.pt", "ssdu": "runs/ssdu_R{R}/best.pt", "mm4": "runs/ssdu_mm4_R{R}/best.pt",
        "supL": "runs/supervisedL_R{R}/best.pt", "ssduL": "runs/ssduL_R{R}/best.pt"}
LAM = {4: 1e-3, 8: 3e-3}

def load_net(p):
    c = torch.load(p, map_location=dev); n = UnrolledNet(n_unrolls=c["args"]["unrolls"], ch=c["args"]["ch"]).to(dev)
    n.load_state_dict(c["model"]); return n.eval()

def recon_all(net, vol):
    return np.stack([center_crop(selfsup.reconstruct(net, s, dev).abs(), *s["target"].shape).cpu().numpy() for s in vol])

@torch.no_grad()
def trace(net, s):
    """x after the initial adjoint and after each unroll (the network 'thinking'), cropped magnitude."""
    y, maps = s["y"].unsqueeze(0).to(dev), s["maps"].unsqueeze(0).to(dev)
    om = selfsup.omega_2d(s["mask"], s["shape"][0]).to(dev)
    x = sense_adjoint(y, maps, om); rhs0 = x; out = [x]
    for t in range(net.T):
        mu = net.log_mu[0].exp(); z = net.regs[0](x)
        x = cg_solve(lambda v: sense_normal(v, maps, om) + mu * v, rhs0 + mu * z, x, net.cg); out.append(x)
    return np.stack([center_crop(o.squeeze(0).abs(), *s["target"].shape).cpu().numpy() for o in out])

if a.stage == "main":
    for R in a.R:
        vol = load_volume(path, R); si = len(vol) // 2; s = vol[si]
        d = {"si": si, "R": R, "target": torch.stack([v["target"] for v in vol]).numpy(), "mask": s["mask"].numpy(),
             "maps": s["maps"].abs().numpy(), "acs": np.array(s["acs"])}
        if R == a.R[0]:
            with h5py.File(path, "r") as f:
                kk = crop_readout(torch.as_tensor(f["kspace"][si + 2], dtype=torch.complex64))
            np.savez_compressed(f"{a.out}/{a.tag}_kfull.npz", k=kk.numpy(), si=si)
        d["zf"] = np.stack([baselines.zero_filled(v).numpy() for v in vol])
        d["cs"] = np.stack([baselines.cs_sense(v, LAM[R], 100, device=dev).numpy() for v in vol])
        om = selfsup.omega_2d(s["mask"], s["shape"][0]); g = torch.Generator().manual_seed(1)
        sp = [selfsup.split_mask(om, 0.4, g) for _ in range(4)]
        d["split_theta"] = np.stack([t.numpy() for t, _ in sp]).astype(np.uint8); d["split_lambda"] = np.stack([l.numpy() for _, l in sp]).astype(np.uint8)
        rest, gam = selfsup.split_mask(om, 0.2, g); d["zs_gamma"] = gam.numpy().astype(np.uint8); d["zs_rest"] = rest.numpy().astype(np.uint8)
        d["zs_pairs"] = np.stack([np.stack([m.numpy() for m in selfsup.split_mask(rest, 0.4, g)]).astype(np.uint8) for _ in range(3)])
        for name, tmpl in CKPT.items():
            p = tmpl.format(R=R)
            if not os.path.exists(p): continue
            net = load_net(p); d[name] = recon_all(net, vol)
            if name in ("sup", "ssdu"): d[f"trace_{name}"] = trace(net, s)
        np.savez_compressed(f"{a.out}/{a.tag}_R{R}.npz", **d); print("saved", a.tag, R, [k for k in d], flush=True)
else:
    for R in a.R:
        vol = load_volume(path, R); si = len(vol) // 2; snaps, eps = [], []
        def hook(ep, model):
            if ep % a.snap_every == 0:
                model.eval(); snaps.append(center_crop(selfsup.reconstruct(model, vol[si], dev).abs(), *vol[si]["target"].shape).cpu().numpy()); eps.append(ep)
        model, info = selfsup.fit_zero_shot(vol, dev=dev, max_epochs=a.zs_epochs, on_epoch=hook)
        rec = recon_all(model, vol)
        np.savez_compressed(f"{a.out}/{a.tag}_zs_R{R}.npz", zs=rec, snaps=np.stack(snaps), snap_epochs=np.array(eps),
                            hist=np.array(info["history"]), si=si, fit_seconds=info["fit_seconds"], epochs=info["epochs"])
        print("saved zs", a.tag, R, info["epochs"], info["fit_seconds"], flush=True)
