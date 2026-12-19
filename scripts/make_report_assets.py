"""Make midterm-report figures + tables -> report/figs, report/tables. CPU is fine.
usage: PYTHONPATH=... python scripts/make_report_assets.py"""
import json, glob, os, sys, h5py, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from mrrecon import baselines, selfsup
from mrrecon.data import load_volume, contrast_of, crop_readout
from mrrecon.masks import make_mask
from mrrecon.ops import rss, center_crop
from mrrecon.unrolled import UnrolledNet
from mrrecon.metrics import psnr, ssim, nmse

RAW, SPL = "/scratch/zab2006/fastmri_brain/raw", json.load(open("/scratch/zab2006/fastmri_brain/splits.json"))
FIG, TAB = "report/figs", "report/tables"; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
COL = {"Zero-filled": "#8c8c8c", "CS (l1-wavelet)": "#e69f00", "SSDU": "#009e73", "Supervised": "#0072b2"}
NAME = {"zf": "Zero-filled", "cs": "CS (l1-wavelet)", "ckpt:runs/ssdu_R4/best.pt": "SSDU", "ckpt:runs/ssdu_R8/best.pt": "SSDU",
        "ckpt:runs/supervised_R4/best.pt": "Supervised", "ckpt:runs/supervised_R8/best.pt": "Supervised"}
def save(n): plt.savefig(f"{FIG}/{n}.png"); plt.close(); print("saved", n)

# ---------- dataset stats ----------
rows = []
for sp, fl in SPL.items():
    for f in fl:
        with h5py.File(f"{RAW}/{f}") as h:
            s = h["kspace"].shape
        rows.append(dict(split=sp, file=f, contrast=contrast_of(f), slices=s[0], coils=s[1], H=s[2], W=s[3]))
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/dataset_volumes.csv", index=False)
summ = D.groupby(["split", "contrast"]).agg(volumes=("file", "count"), slices=("slices", "sum"),
                                              coils_min=("coils", "min"), coils_max=("coils", "max")).reset_index()
summ.to_csv(f"{TAB}/dataset_summary.csv", index=False); print(summ)

order = ["train", "val", "test_id", "test_shift"]; cc = {"AXT2": "#4c78a8", "AXT1POST": "#f58518", "AXFLAIR": "#54a24b"}
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
bot = np.zeros(4)
for c in cc:
    v = np.array([((D.split == s) & (D.contrast == c)).sum() for s in order]); ax[0].bar(order, v, bottom=bot, color=cc[c], label=c); bot += v
ax[0].set_ylabel("volumes"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) Volumes per split / contrast")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["train", "val", "test\n(in-dist.)", "test\n(shift)"])
cs_ = sorted(D.coils.unique()); w_ = .27
for i, c in enumerate(cc):
    ax[1].bar(np.arange(len(cs_)) + (i - 1) * w_, [((D.contrast == c) & (D.coils == q)).sum() for q in cs_], w_, color=cc[c], label=c)
ax[1].set_xticks(range(len(cs_))); ax[1].set_xticklabels(cs_); ax[1].set_xlabel("physical receive coils per volume"); ax[1].set_ylabel("volumes")
ax[1].set_title("(b) Coil count (all compressed to 8)")
save("fig_dataset_splits")

# ---------- example slices, fully-sampled, one per contrast ----------
def full_slice(f, frac=.5):
    with h5py.File(f"{RAW}/{f}") as h:
        n = h["kspace"].shape[0]; k = torch.as_tensor(h["kspace"][int(n * frac)], dtype=torch.complex64)
    k = crop_readout(k, 320); return k, center_crop(rss(k), 320, min(320, k.shape[-1]))
ex = {"AXT2": SPL["test_id"][3], "AXT1POST": SPL["test_id"][0], "AXFLAIR": SPL["test_shift"][0]}
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.4))
for a, (c, f) in zip(ax, ex.items()):
    _, im = full_slice(f); a.imshow(im, cmap="gray", vmax=np.percentile(im, 99.5)); a.axis("off")
    a.set_title(f"{c}" + (" (held out)" if c == "AXFLAIR" else ""), fontsize=8, color="#d62728" if c == "AXFLAIR" else "k")
save("fig_contrasts")

# ---------- k-space + masks + zero-filled ----------
f = ex["AXT2"]; k, ref = full_slice(f); W = k.shape[-1]
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.8))
ax[0, 0].imshow(np.log1p(1e3 * (k[0].abs() / k[0].abs().max()).numpy()), cmap="magma"); ax[0, 0].set_title("fully sampled\nk-space (coil 1, log)", fontsize=7)
for j, (R, kind) in enumerate([(4, "equispaced"), (8, "equispaced"), (4, "random")]):
    m = make_mask(kind, W, R, seed=0); ax[0, j + 1].vlines(np.where(m.numpy() > 0)[0], 0, 1, lw=.5, color="k"); ax[0, j + 1].set_xlim(0, W); ax[0, j + 1].set_ylim(0, 1); ax[0, j + 1].spines[:].set_visible(True)
    ax[0, j + 1].set_title(f"{kind}, R={R}\n({int(m.sum())}/{W} lines)", fontsize=7)
ax[1, 0].imshow(ref, cmap="gray", vmax=np.percentile(ref, 99.5)); ax[1, 0].set_title("target (RSS)", fontsize=7)
from mrrecon.data import prepare_slice
for j, R in enumerate([4, 8]):
    m = make_mask("equispaced", W, R, seed=0); s = prepare_slice(k, R, m); zf = baselines.zero_filled(s)
    ax[1, j + 1].imshow(zf, cmap="gray", vmax=np.percentile(s["target"], 99.5)); ax[1, j + 1].set_title(f"zero-filled, R={R}", fontsize=7)
a, b = s["acs"]; ax[1, 3].plot(m.numpy(), lw=.6, color="k"); ax[1, 3].axvspan(a, b, color="#e69f00", alpha=.4, label="ACS band"); ax[1, 3].legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.55))
ax[1, 3].set_title("R=8 mask profile", fontsize=7); ax[1, 3].set_yticks([0, 1]); ax[1, 3].set_xlabel("phase-encode index", fontsize=7)
for a_ in list(ax[0]) + list(ax[1, :3]): a_.set_xticks([]); a_.set_yticks([])
save("fig_kspace_masks")

# ---------- ESPIRiT maps ----------
m4 = make_mask("equispaced", W, 4, seed=0); s4 = prepare_slice(k, 4, m4)
fig, ax = plt.subplots(2, 8, figsize=(8, 2.3))
for c in range(8):
    ax[0, c].imshow(s4["maps"][c].abs(), cmap="viridis", vmin=0, vmax=1)
    ax[1, c].imshow(s4["maps"][c].angle(), cmap="twilight"); ax[0, c].axis("off"); ax[1, c].axis("off")
ax[0, 0].set_title("ESPIRiT map magnitude (8 virtual coils)", fontsize=7, loc="left"); ax[1, 0].set_title("phase", fontsize=7, loc="left")
save("fig_espirit_maps")

# ---------- SSDU split illustration ----------
om = selfsup.omega_2d(make_mask("equispaced", W, 4, seed=0), 64)
th, lam = selfsup.split_mask(om, .4, torch.Generator().manual_seed(1))
fig, ax = plt.subplots(1, 3, figsize=(6.5, 1.9))
for a_, mm, t in zip(ax, [om, th, lam], [r"$\Omega$: acquired", r"$\Theta$ (60%): data consistency", r"$\Lambda$ (40%): loss"]):
    a_.imshow(mm, cmap="gray_r", aspect="auto", interpolation="nearest"); a_.set_title(t, fontsize=8); a_.set_xticks([]); a_.set_yticks([])
save("fig_ssdu_split")

# ---------- training curves ----------
fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
for j, mode in enumerate(["supervised", "ssdu"]):
    for R, ls in [(4, "-"), (8, "--")]:
        L = json.load(open(f"runs/{mode}_R{R}/log.json")); e = [l["epoch"] + 1 for l in L]
        ax[j].plot(e, [l["train"] for l in L], ls, color="#0072b2" if mode == "supervised" else "#009e73", alpha=.5, label=f"R={R} train")
        ax[j].plot(e, [l["val"] for l in L], ls, color="#d55e00", label=f"R={R} val")
    ax[j].set_xlabel("epoch"); ax[j].set_title(["(a) Supervised: L1 + (1-SSIM)", "(b) SSDU: k-space loss on $\\Lambda$"][j]); ax[j].legend(frameon=False, fontsize=6)
ax[0].set_ylabel("loss")
save("fig_training_curves")

# ---------- CS lambda sweep ----------
fig, ax = plt.subplots(1, 2, figsize=(6, 2.4))
for R in (4, 8):
    r = []
    for p in glob.glob(f"results/v2/cs_val_R{R}_lam*.csv"):
        d = pd.read_csv(p); d = d[d.method == "cs"]; r.append((float(p.split("lam")[1][:-4]), d.psnr.mean(), d.ssim.mean()))
    r.sort(); lam = [x[0] for x in r]
    for i, nm in enumerate(["PSNR (dB)", "SSIM"]):
        ax[i].semilogx(lam, [x[1 + i] for x in r], "o-", label=f"R={R}"); ax[i].set_xlabel(r"$\lambda$"); ax[i].set_ylabel(nm)
ax[0].legend(frameon=False); ax[0].set_title("CS sweep, 8 val volumes"); 
save("fig_cs_sweep")

# ---------- results table + bars ----------
R_ = pd.concat([pd.read_csv(f"results/v2/mid_R{R}.csv") for R in (4, 8)])
R_["Method"] = R_.method.map(NAME)
R_["Method"] = R_.apply(lambda r: NAME.get(r.method) or ("SSDU" if "ssdu" in r.method else "Supervised" if "sup" in r.method else r.method), axis=1)
print(R_.method.unique())
T = R_.groupby(["R", "Method"]).agg(psnr=("psnr", "mean"), psnr_sd=("psnr", "std"), ssim=("ssim", "mean"), ssim_sd=("ssim", "std"),
                                    nmse=("nmse", "mean"), nmse_sd=("nmse", "std"), sec=("recon_seconds", "mean"), n=("file", "count")).reset_index()
T.to_csv(f"{TAB}/results_test_id.csv", index=False)
with open(f"{TAB}/results_test_id.md", "w") as fh:
    fh.write("| R | Method | NMSE | PSNR (dB) | SSIM | Recon time / vol (s) |\n|---|---|---|---|---|---|\n")
    for _, r in T.sort_values(["R", "psnr"]).iterrows():
        fh.write(f"| {r.R} | {r.Method} | {r.nmse:.3f} ± {r.nmse_sd:.3f} | {r.psnr:.2f} ± {r.psnr_sd:.2f} | {r.ssim:.3f} ± {r.ssim_sd:.3f} | {r.sec:.2f} |\n")
print(open(f"{TAB}/results_test_id.md").read())
meths = list(COL)
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.5), gridspec_kw={"wspace": .4})
for i, (mt, lab) in enumerate([("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("nmse", "NMSE")]):
    for j, R in enumerate((4, 8)):
        for q, M in enumerate(meths):
            v = R_[(R_.R == R) & (R_.Method == M)][mt].values; x = j + (q - 1.5) * .2
            ax[i].bar(x, v.mean(), .19, color=COL[M], label=M if (i == 0 and j == 0) else None, yerr=v.std(ddof=1), capsize=1.5) if False else \
            ax[i].bar(x, v.mean(), .19, color=COL[M], label=M if (i == 0 and j == 0) else None, yerr=v.std(ddof=1), capsize=1.5, ecolor="#333", error_kw={"lw": .7})
            ax[i].scatter([x] * len(v), v, s=5, color="k", alpha=.5, zorder=3, lw=0)
    ax[i].set_xticks([0, 1]); ax[i].set_xticklabels(["R=4", "R=8"]); ax[i].set_ylabel(lab)
    if mt == "psnr": ax[i].set_ylim(20, 38)
ax[0].legend(frameon=False, fontsize=6, loc="upper right")
fig.suptitle("Test (in-distribution), 6 volumes; bars = mean ± SD, dots = volumes", fontsize=8, y=1.02)
save("fig_results_bars")

# accuracy vs time
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for _, r in T.iterrows():
    ax.scatter(r.sec, r.psnr, color=COL[r.Method], marker="o" if r.R == 4 else "s", s=40)
    ax.annotate(f"{r.Method.split(' ')[0]} R{r.R}", (r.sec, r.psnr), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("reconstruction time per volume (s, log)"); ax.set_ylabel("PSNR (dB)")
save("fig_psnr_vs_time")

# ---------- qualitative recon + error maps ----------
dev = "cpu"; torch.set_num_threads(2)
def load(p):
    c = torch.load(p, map_location=dev); n = UnrolledNet(n_unrolls=c["args"]["unrolls"], ch=c["args"]["ch"]); n.load_state_dict(c["model"]); return n.eval()
f = SPL["test_id"][3]  # AXT2 test volume
nz = h5py.File(f"{RAW}/{f}")["kspace"].shape[0]; sl = nz // 2
for R, lam in [(4, 1e-3), (8, 3e-3)]:
    s = load_volume(f"{RAW}/{f}", R, "equispaced", slices=[sl])[0]
    tgt = s["target"].numpy(); out = {"Target": tgt, "Zero-filled": baselines.zero_filled(s).numpy(), "CS (l1-wavelet)": baselines.cs_sense(s, lam, 100).numpy()}
    for nm, md in [("SSDU", "ssdu"), ("Supervised", "supervised")]:
        out[nm] = center_crop(selfsup.reconstruct(load(f"runs/{md}_R{R}/best.pt"), s, dev).abs(), *tgt.shape).numpy()
    vm = np.percentile(tgt, 99.7); names = list(out)
    fig, ax = plt.subplots(3, 5, figsize=(8.2, 5.4), gridspec_kw={"hspace": .05, "wspace": .03})
    ys, xs = np.unravel_index(np.argmax(np.abs(out["Zero-filled"] - tgt)[80:240, 80:240]), (160, 160)); ys += 80; xs += 80
    y0, x0 = max(0, ys - 30), max(0, xs - 30)
    for j, nm in enumerate(names):
        im = out[nm]; ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=vm); ax[1, j].imshow(np.abs(im - tgt), cmap="inferno", vmin=0, vmax=vm * .25)
        ax[2, j].imshow(im[y0:y0 + 60, x0:x0 + 60], cmap="gray", vmin=0, vmax=vm)
        t = nm if nm == "Target" else f"{nm}\n{psnr(im, tgt):.1f} dB / SSIM {ssim(im[None], tgt[None]):.3f}"; ax[0, j].set_title(t, fontsize=7)
        ax[0, j].add_patch(plt.Rectangle((x0, y0), 60, 60, fill=False, ec="#e69f00", lw=.8))
    for a_ in ax.ravel(): a_.set_xticks([]); a_.set_yticks([])
    ax[1, 0].text(.5, .5, "(reference)", ha="center", va="center", transform=ax[1, 0].transAxes, fontsize=7, color="w")
    ax[0, 0].set_ylabel("recon"); ax[1, 0].set_ylabel("|error|"); ax[2, 0].set_ylabel("zoom ROI"); ax[1, 0].axis("off") if False else None
    fig.suptitle(f"R={R}, AXT2 test volume, slice {sl} (single-slice metrics)", fontsize=8, y=.99)
    save(f"fig_recon_R{R}")
