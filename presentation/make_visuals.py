"""Render presentation visuals (GIFs + figures) from the real-data dumps made by dump_recons.py.
Runs with the SYSTEM python (matplotlib, imageio, numpy):  python3 presentation/make_visuals.py [--only name ...]
Outputs -> presentation/out/
"""
import argparse, os, csv, glob, collections, statistics as st
import numpy as np, imageio.v2 as imageio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

DARK = os.environ.get("DARK") == "1"          # DARK=1 python3 presentation/make_visuals.py  -> black-background versions in presentation/out_dark/
D, OUT = "presentation/data", "presentation/out_dark" if DARK else "presentation/out"; os.makedirs(OUT, exist_ok=True)
def T(light, dark): return dark if DARK else light
BG, FG = T("white", "black"), T("black", "white")
LINE, MUTED = T("#333", "#d0d0d0"), T("#555", "#b0b0b0")
OFFC, ONC = T("#f3f3f3", "#1c1c1c"), T("#222222", "#e8e8e8")
CSC, MM4 = T("#a06c00", "#E69F00"), T("#0072B2", "#3d9be0")
B1, B2, B3, B4 = T("#eeeeff", "#2b2b5c"), T("#dddddd", "#4a4a4a"), T("#ffe8cc", "#5c3a12"), T("#d7ecff", "#123a5c")
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": FG, "xtick.color": FG, "ytick.color": FG,
                     "grid.color": T("#b0b0b0", "#666666"), "legend.facecolor": BG, "legend.edgecolor": MUTED, "font.size": 15, "font.family": "DejaVu Sans", "axes.titlesize": 17, "axes.spines.top": False, "axes.spines.right": False})
COL = {"zf": "#8C8C8C", "cs": "#E69F00", "ssdu": "#56B4E9", "mm4": MM4, "zs": "#009E73", "sup": "#D55E00", "supL": "#CC79A7", "ssduL": "#999933"}
NAME = {"gt": "Fully sampled (truth)", "zf": "Zero-filled", "cs": "Compressed sensing", "ssdu": "SSDU (dataset, no refs)", "mm4": "Multi-mask SSDU",
        "zs": "Zero-shot (this scan only)", "sup": "Supervised (needs refs)", "supL": "Supervised, large", "ssduL": "SSDU, large"}

def fft2c(x): return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
def ifft2c(k): return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
def rss(k): return np.sqrt((np.abs(ifft2c(k)) ** 2).sum(0))
def psnr(p, t): return 10 * np.log10(t.max() ** 2 / np.mean((t - p) ** 2))
def load(tag, R): return dict(np.load(f"{D}/{tag}_R{R}.npz"))
def frame(fig):
    fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig); return a
def gif(name, frames, fps=8, hold_last=12, loop=0):
    frames = list(frames) + [frames[-1]] * hold_last
    h = min(f.shape[0] for f in frames); w = min(f.shape[1] for f in frames)
    imageio.mimsave(f"{OUT}/{name}.gif", [f[:h, :w] for f in frames], duration=1000 / fps, loop=loop); print("wrote", name + ".gif", len(frames), "frames")
def save(fig, name): fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight", facecolor=BG); plt.close(fig); print("wrote", name + ".png")
def show(ax, im, vmax=None, title=None, tc=FG, cmap="gray"):
    ax.imshow(im, cmap=cmap, vmin=0, vmax=vmax if vmax else im.max()); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, color=tc, fontsize=15)
def klog(k, ref=None):                                    # coil-combined k-space magnitude for display (ref = scale of the FULL k-space)
    m = np.sqrt((np.abs(k) ** 2).sum(0)); sc = np.percentile(np.sqrt((np.abs(ref if ref is not None else k) ** 2).sum(0)), 99.5) + 1e-12; return np.log1p(m / sc * 60)

def equi_mask(W, R, cf=None):
    cf = {1: 1, 2: .16, 3: .10, 4: .08, 6: .05, 8: .04}[R] if cf is None else cf
    m = np.zeros(W); n = int(round(W * cf)); a = (W - n + 1) // 2; m[a:a + n] = 1
    if R > 1: m[np.round(np.arange(0, W - 1e-6, (R * (n - W)) / (n * R - W))).astype(int)] = 1
    return m

# ---------------------------------------------------------------- concept visuals
def v_kspace_scan():
    """Scan-time concept: lines acquired over time, image forming, full vs R=4 (real multi-coil data)."""
    k = np.load(f"{D}/t2_kfull.npz")["k"]; C, H, W = k.shape; m4 = equi_mask(W, 4); ref = rss(k); vmax = np.percentile(ref, 99.5)
    step = 8; frames = []
    for n in list(range(0, W, step)) + [W]:
        fig, ax = plt.subplots(2, 3, figsize=(13, 7.6), gridspec_kw={"width_ratios": [1, 1, .55]})
        for r, (lab, mk) in enumerate([("Fully sampled", np.ones(W)), ("Accelerated R = 4", m4)]):
            got = np.zeros(W); got[:n] = mk[:n]; kk = k * got
            ax[r, 0].imshow(klog(kk), cmap="magma", vmin=0, vmax=klog(k).max(), aspect="auto"); ax[r, 0].set_title(f"{lab}: k-space", fontsize=14)
            show(ax[r, 1], rss(kk) if got.any() else np.zeros_like(ref), vmax, "image so far")
            used = int(got.sum()); tot = int(mk.sum()); ax[r, 2].barh([0], [100 * used / W], color="#D55E00" if r == 0 else "#009E73", height=.5)
            ax[r, 2].set_xlim(0, 100); ax[r, 2].set_yticks([]); ax[r, 2].set_xlabel("scan time (% of full)"); ax[r, 2].set_title(f"{used}/{tot} lines", fontsize=13)
            ax[r, 0].set_xticks([]); ax[r, 0].set_yticks([])
        fig.suptitle("An MRI scan fills k-space line by line: fewer lines = shorter scan", fontsize=18, y=.99); fig.tight_layout(); frames.append(frame(fig))
    gif("g1_kspace_scan", frames, fps=7, hold_last=14)

def v_aliasing():
    k = np.load(f"{D}/t2_kfull.npz")["k"]; C, H, W = k.shape; ref = rss(k); vmax = ref.max() * .85; Rs = [1, 2, 3, 4, 6, 8]; frames = []
    for R in Rs:
        m = equi_mask(W, R); im = rss(k * m)
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1, 1]})
        show(ax[0], ref, vmax, "Fully sampled"); show(ax[1], im, vmax, f"Zero-filled, R = {R}")
        ax[2].imshow(np.tile(m, (60, 1)), cmap="gray", aspect="auto"); ax[2].set_title(f"sampled lines ({int(m.sum())}/{W})", fontsize=14); ax[2].set_yticks([]); ax[2].set_xticks([])
        fig.suptitle("Skipping lines folds the image onto itself (aliasing)", fontsize=18); fig.tight_layout(); frames.append(frame(fig))
    gif("g2_aliasing_vs_R", frames, fps=1.3, hold_last=2)

def v_coils():
    k = np.load(f"{D}/t2_kfull.npz")["k"]; imgs = np.abs(ifft2c(k)); C = imgs.shape[0]; sel = np.linspace(0, C - 1, 8).astype(int)
    fig, ax = plt.subplots(2, 5, figsize=(16, 7)); gs = ax[0, 0].get_gridspec()
    for a in ax[:, 4]: a.remove()
    axr = fig.add_subplot(gs[:, 4]); show(axr, rss(k), None, "Combined\n(root-sum-of-squares)")
    for i, c in enumerate(sel): show(ax[i // 4, i % 4], imgs[c], imgs[c].max() * .9, f"coil {c + 1}")
    fig.suptitle(f"Each receive coil sees the brain with its own sensitivity ({C} coils in this scan)", fontsize=18); fig.tight_layout(); save(fig, "f3_multicoil")

def v_ssdu_split():
    d = load("t2", 4); th, lam = d["split_theta"], d["split_lambda"]; om = (th[0] + lam[0]); frames = []
    cols = [ONC, "#56B4E9", "#D55E00"]
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([OFFC, "#56B4E9", "#D55E00"])
    for i in range(4):
        for rep in range(3):
            fig, ax = plt.subplots(1, 3, figsize=(14, 5))
            ax[0].imshow(om, cmap=ListedColormap([OFFC, ONC]), aspect="auto", interpolation="nearest"); ax[0].set_title("Measured samples Ω\n(all we have)", fontsize=15)
            ax[1].imshow(th[i], cmap=ListedColormap([OFFC, "#56B4E9"]), aspect="auto", interpolation="nearest"); ax[1].set_title("Θ (60%): network input\n+ data consistency", fontsize=15, color=MM4)
            ax[2].imshow(lam[i], cmap=ListedColormap([OFFC, "#D55E00"]), aspect="auto", interpolation="nearest"); ax[2].set_title("Λ (40%): hidden → the loss\n|| predicted − measured || on Λ", fontsize=15, color="#D55E00")
            for a in ax: a.set_xticks([]); a.set_yticks([])
            fig.suptitle(f"SSDU: no reference image — split the measured data itself (new random split #{i + 1})", fontsize=17); fig.tight_layout(); frames.append(frame(fig))
    gif("g4_ssdu_split", frames, fps=4, hold_last=4)

def v_zs_split():
    d = load("t2", 4); from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.6)); om = d["zs_rest"] + d["zs_gamma"]
    ax[0].imshow(om, cmap=ListedColormap([OFFC, ONC]), aspect="auto", interpolation="nearest"); ax[0].set_title("this scan's Ω", fontsize=14)
    ax[1].imshow(d["zs_gamma"], cmap=ListedColormap([OFFC, "#CC79A7"]), aspect="auto", interpolation="nearest"); ax[1].set_title("Γ 20%: early-stopping\nvalidation", fontsize=14, color="#CC79A7")
    for j in range(2):
        t, l = d["zs_pairs"][j]; ax[2 + j].imshow(t * 1 + l * 2, cmap=ListedColormap([OFFC, "#56B4E9", "#D55E00"]), aspect="auto", interpolation="nearest")
        ax[2 + j].set_title(f"training pair {j + 1}/K=10\nΘ (blue) → predict Λ (orange)", fontsize=14)
    ax[4].axis("off"); ax[4].text(0, .5, "Fit a fresh network\non this one scan only\n(≈100 epochs, ≈3 min on GPU)", fontsize=16, va="center")
    for a in ax[:4]: a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Zero-shot: split THIS scan's samples three ways, train from scratch, stop on Γ", fontsize=18); fig.tight_layout(); save(fig, "f5_zeroshot_split")

def box(ax, x, y, w, h, text, fc, ec=LINE, fs=13, tc=FG):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02", fc=fc, ec=ec, lw=1.6)); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)
def arrow(ax, x0, y0, x1, y1): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=2, color=LINE))

def v_ladder():
    fig, ax = plt.subplots(figsize=(15, 6.5)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    rows = [("Supervised", "needs fully sampled images\nfor every training scan", "sup", "most accurate"), ("SSDU / multi-mask SSDU", "needs only undersampled data,\nbut many scans", "ssdu", "no reference images"),
            ("Zero-shot", "needs ONLY the scan\nbeing reconstructed", "zs", "no dataset at all"), ("Compressed sensing", "no training;\nhand-made wavelet prior", "cs", "slow, per scan")]
    ax.text(.5, .97, "Same network, same physics — only the supervision changes", ha="center", fontsize=19, fontweight="bold")
    ax.annotate("", xy=(.97, .08), xytext=(.03, .08), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=MUTED)); ax.text(.5, .02, "less supervision / less data  →", ha="center", fontsize=14, color=MUTED)
    for i, (t, sub, key, tag) in enumerate(rows):
        x = .03 + i * .24; box(ax, x, .38, .22, .42, "", COL[key] + "33", COL[key]); ax.text(x + .11, .72, t, ha="center", fontsize=15, fontweight="bold", color=FG)
        ax.text(x + .11, .57, sub, ha="center", va="center", fontsize=12.5); ax.text(x + .11, .43, tag, ha="center", fontsize=12.5, style="italic", color=COL[key] if key != "cs" else CSC)
    fig.tight_layout(); save(fig, "f6_ladder")

def v_pipeline():
    fig, ax = plt.subplots(figsize=(17, 5.4)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, .01, .52, .11, .26, "undersampled\nk-space  y", B1, fs=13); box(ax, .15, .52, .11, .26, "ESPIRiT\ncoil maps  S", B1, fs=13); box(ax, .29, .52, .10, .26, "x₀ = Aᴴy", B2, fs=14)
    arrow(ax, .12, .65, .15, .65); arrow(ax, .26, .65, .29, .65); arrow(ax, .39, .65, .43, .65)
    for i in range(3):
        xx = .43 + i * .15; box(ax, xx, .54, .06, .22, "CNN\nprior", B3, fs=12); box(ax, xx + .065, .54, .06, .22, "data\nconsist.", B4, fs=12)
        if i < 2: arrow(ax, xx + .125, .65, xx + .15, .65)
    ax.plot([.43, .43 + 2 * .15 + .125], [.84, .84], color=MUTED, lw=2); ax.text(.545, .87, "repeated 8–10×, weights shared (learned prior ↔ physics)", fontsize=14, ha="center")
    arrow(ax, .86, .65, .895, .65); ax.text(.925, .65, "x̂", fontsize=26, ha="center", va="center"); ax.text(.925, .52, "recon.", fontsize=12, ha="center")
    ax.text(.01, .36, "forward model:   A = M · F · S     (sampling mask · Fourier transform · coil sensitivities)", fontsize=15)
    ax.text(.01, .20, "One network, three ways to train it:", fontsize=15, fontweight="bold")
    for j, (t, c) in enumerate([("supervised:  loss vs. the true image", COL["sup"]), ("SSDU:  loss on held-out k-space Λ", COL["ssdu"]), ("zero-shot:  trained from scratch on one scan", COL["zs"])]):
        ax.text(.01 + j * .33, .08, t, fontsize=14, color=c if j else COL["sup"], fontweight="bold")
    fig.tight_layout(); save(fig, "f7_pipeline")

# ---------------------------------------------------------------- real reconstructions
def best_slice_tag(tag):
    pass

def v_recon_grid(tag="t2", R=8, methods=("zf", "cs", "ssdu", "zs", "sup"), name=None, roi=None):
    d = load(tag, R); z = dict(np.load(f"{D}/{tag}_zs_R{R}.npz")) if os.path.exists(f"{D}/{tag}_zs_R{R}.npz") else None
    if z is not None: d["zs"] = z["zs"]
    methods = [m for m in methods if m in d]; si = int(d["si"]); gt = d["target"][si]; vmax = gt.max() * .9
    n = len(methods) + 1; fig, ax = plt.subplots(2, n, figsize=(3.3 * n, 7.2))
    show(ax[0, 0], gt, vmax, "Fully sampled\n(truth)"); ax[1, 0].axis("off"); ax[1, 0].text(.5, .5, f"R = {R}\nslice {si}\nerror maps\n(brighter = worse)", ha="center", va="center", fontsize=15)
    if roi is None:
        H, W = gt.shape; roi = (int(H * .28), int(W * .30), int(H * .22))                  # y, x, size around the brain interior
    for j, m in enumerate(methods, 1):
        im = d[m][si]; p = psnr(im, gt); show(ax[0, j], im, vmax, f"{NAME[m].split(' (')[0]}\n{p:.1f} dB", tc=COL[m] if m != "cs" else CSC)
        show(ax[1, j], np.abs(im - gt), vmax * .35, None, cmap="inferno")
        ax[0, j].add_patch(Rectangle((roi[1], roi[0]), roi[2], roi[2], fill=False, ec="#00ff88", lw=1.5))
    ax[0, 0].add_patch(Rectangle((roi[1], roi[0]), roi[2], roi[2], fill=False, ec="#00ff88", lw=1.5))
    fig.suptitle(f"{'AXT2 (in-distribution)' if tag == 't2' else 'AXFLAIR (contrast never seen in training)'} — one slice, {R}× acceleration", fontsize=17, y=1.0)
    fig.tight_layout(); save(fig, name or f"f8_recon_{tag}_R{R}")

def v_slices_gif(tag="t2", R=8, methods=("zf", "cs", "ssdu", "zs", "sup")):
    d = load(tag, R); z = f"{D}/{tag}_zs_R{R}.npz"
    if os.path.exists(z): d["zs"] = np.load(z)["zs"]
    methods = [m for m in methods if m in d]; S = d["target"].shape[0]; vmax = d["target"].max() * .9; frames = []
    for s in list(range(S)) + list(range(S - 2, 0, -1)):
        fig, ax = plt.subplots(1, len(methods) + 1, figsize=(3.2 * (len(methods) + 1), 3.9))
        show(ax[0], d["target"][s], vmax, "Truth")
        for j, m in enumerate(methods, 1): show(ax[j], d[m][s], vmax, f"{NAME[m].split(' (')[0]}\n{psnr(d[m][s], d['target'][s]):.1f} dB", tc=COL[m] if m != "cs" else CSC)
        fig.suptitle(f"Scrolling through the brain — R = {R} (slice {s + 1}/{S}; dB are per-slice)", fontsize=15); fig.tight_layout(rect=[0, 0, 1, .91]); frames.append(frame(fig))
    gif(f"g9_slices_{tag}_R{R}", frames, fps=4, hold_last=0)

def v_flicker(tag="t2", R=8):
    d = load(tag, R); z = f"{D}/{tag}_zs_R{R}.npz"
    if os.path.exists(z): d["zs"] = np.load(z)["zs"]
    si = int(d["si"]); gt = d["target"][si]; vmax = gt.max() * .9; frames = []
    for m in [x for x in ("zf", "cs", "ssdu", "zs", "sup") if x in d]:
        for im, t, c in [(gt, "Fully sampled (truth)", FG)] * 2 + [(d[m][si], f"{NAME[m]}: {psnr(d[m][si], gt):.1f} dB", COL[m])] * 2:
            fig, ax = plt.subplots(figsize=(5.6, 5.9)); show(ax, im, vmax, t, tc=c); fig.tight_layout(); frames.append(frame(fig))
    gif(f"g10_flicker_{tag}_R{R}", frames, fps=2.2, hold_last=0)

def v_unroll(tag="t2", R=8):
    d = load(tag, R); si = int(d["si"]); gt = d["target"][si]; vmax = gt.max() * .9; keys = [k for k in ("trace_sup", "trace_ssdu") if k in d]; T = d[keys[0]].shape[0]; frames = []
    for t in list(range(T)) + [T - 1] * 0:
        fig, ax = plt.subplots(1, len(keys) + 1, figsize=(4.3 * (len(keys) + 1), 4.8))
        show(ax[0], gt, vmax, "Truth")
        for j, k in enumerate(keys, 1):
            nm = "Supervised" if k.endswith("sup") else "SSDU"; show(ax[j], d[k][t], vmax, f"{nm}: " + ("start: Aᴴy" if t == 0 else f"after iteration {t}") + f"\n{psnr(d[k][t], gt):.1f} dB", tc=COL[k.split('_')[1]])
        fig.suptitle("Inside the unrolled network: each iteration = learned CNN step + physics (data-consistency) step", fontsize=14); fig.tight_layout(rect=[0, 0, 1, .92]); frames.append(frame(fig))
    gif(f"g11_unrolled_iterations_{tag}_R{R}", frames, fps=2, hold_last=4)

def v_zs_fit(tag="t2", R=8):
    z = dict(np.load(f"{D}/{tag}_zs_R{R}.npz")); d = load(tag, R); si = int(d["si"]); gt = d["target"][si]; vmax = gt.max() * .9; snaps, eps, hist = z["snaps"], z["snap_epochs"], z["hist"]; frames = []
    for i, (im, ep) in enumerate(zip(snaps, eps)):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.25]})
        show(ax[0], d["zf"][si], vmax, f"Zero-filled\n{psnr(d['zf'][si], gt):.1f} dB"); show(ax[1], im, vmax, f"Zero-shot, epoch {ep}\n{psnr(im, gt):.1f} dB (vs truth, display only)", tc=COL["zs"])
        e = np.arange(len(hist)); ax[2].plot(e, hist[:, 0], color="#56B4E9", label="loss on Λ (train)"); ax[2].plot(e, hist[:, 1], color="#CC79A7", label="loss on Γ (validation)"); ax[2].axvline(ep, color=FG, lw=1.2)
        ax[2].set_yscale("log"); ax[2].set_xlabel("epoch"); ax[2].set_ylabel("k-space loss"); ax[2].legend(fontsize=11); ax[2].set_title("fitting only this scan's own samples", fontsize=14)
        fig.suptitle(f"Zero-shot learning: a fresh network learns to reconstruct one scan (R = {R})", fontsize=17); fig.tight_layout(); frames.append(frame(fig))
    gif(f"g12_zeroshot_fitting_{tag}_R{R}", frames, fps=6, hold_last=14)

# ---------------------------------------------------------------- results charts
MET = ["zf", "cs", "ssdu", "mm4", "zs", "sup"]
def _name(m): return "zs" if m == "zs" else "zf" if m == "zf" else "cs" if m == "cs" else "sup" if "supervised" in m and "L_" not in m else "supL" if "supervisedL" in m else "mm4" if "mm4" in m else "ssduL" if "ssduL" in m else "ssdu"
def results():
    SRC = {"In-distribution": ["results/v2/mid_R4.csv", "results/v2/mid_R8.csv", "results/v3/zs_id.csv", "results/v3/mm_id.csv"], "New contrast\n(AXFLAIR)": glob.glob("results/v3/*shift_flair.csv"),
           "Unseen mask\n(random)": glob.glob("results/v3/*mask_random.csv"), "Unseen mask\n(Gaussian)": glob.glob("results/v3/*mask_gaussian.csv")}
    out = collections.OrderedDict()
    for c, fs in SRC.items():
        seen, acc = set(), collections.defaultdict(list)
        for f in fs:
            for r in csv.DictReader(open(f)):
                k = (r["R"], _name(r["method"]), r["file"])
                if k in seen: continue
                seen.add(k); acc[(int(r["R"]), _name(r["method"]))].append((float(r["psnr"]), float(r["ssim"]), float(r["recon_seconds"]) + (0 if r["method"] != "zs" else 0)))
        out[c] = acc
    return out

def v_results_bars():
    res = results(); ms = ["zf", "cs", "ssdu", "zs", "sup"]; fig, ax = plt.subplots(1, 2, figsize=(17, 5.6), sharey=True)
    for a, R in zip(ax, (4, 8)):
        for i, m in enumerate(ms):
            vals = [st.mean(x[0] for x in res[c][(R, m)]) if res[c].get((R, m)) else np.nan for c in res]
            bars = a.bar(np.arange(len(res)) + i * .16 - .32, vals, .16, color=COL[m], label=NAME[m].split(" (")[0])
        a.set_xticks(range(len(res))); a.set_xticklabels(list(res), fontsize=13); a.set_ylim(22, 36.5); a.set_title(f"{R}× acceleration"); a.grid(axis="y", alpha=.3)
    ax[0].set_ylabel("PSNR (dB), mean of 6 test volumes"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=13, frameon=False); fig.tight_layout(rect=[0, .08, 1, 1]); save(fig, "f13_results_psnr")

def v_pareto():
    t = {}
    for f in glob.glob("results/v3/timing/id_R*.csv"):
        for r in csv.DictReader(open(f)): t.setdefault((int(r["R"]), _name(r["method"])), []).append((float(r["psnr"]), float(r["recon_seconds"])))
    src = "clean timing run" if t else "earlier (unsynchronised) timings"
    if not t:
        for f in ["results/v2/mid_R4.csv", "results/v2/mid_R8.csv", "results/v3/zs_id.csv"]:       # mm4 omitted: its eval ran on CPU, not comparable
            for r in csv.DictReader(open(f)): t.setdefault((int(r["R"]), _name(r["method"])), []).append((float(r["psnr"]), float(r["recon_seconds"])))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), sharey=False)
    for a, R in zip(ax, (4, 8)):
        for m in ["zf", "cs", "ssdu", "mm4", "zs", "sup"]:
            if (R, m) in t: p = st.mean(x[0] for x in t[(R, m)]); s = st.mean(x[1] for x in t[(R, m)]); a.scatter(s, p, s=230, color=COL[m], zorder=3); up = ("ssdu" if st.mean(x[0] for x in t[(R, "ssdu")]) >= st.mean(x[0] for x in t[(R, "mm4")]) else "mm4") if (R, "ssdu") in t and (R, "mm4") in t else "ssdu"; a.annotate(NAME[m].split(" (")[0], (s, p), textcoords="offset points", xytext=(10, (7 if m == up else -14) if m in ("ssdu", "mm4") else -4), fontsize=12)
        a.set_xscale("log"); a.set_xlim(5e-3, 1e3); a.set_xlabel("reconstruction time per volume (s, log scale)"); a.set_title(f"{R}× acceleration"); a.grid(alpha=.3)
    ax[0].set_ylabel("PSNR (dB)"); fig.suptitle(f"Accuracy vs. cost (in-distribution; {src})", fontsize=16); fig.tight_layout(); save(fig, "f14_accuracy_vs_time")

# ---------------------------------------------------------------- background / concept figures
def v_kspace_concept():
    """What k-space is: centre = overall brightness/contrast, outer = fine detail. Real multi-coil slice."""
    k = np.load(f"{D}/t2_kfull.npz")["k"]; C, H, W = k.shape; cm = np.zeros((H, W)); h, w = int(H * .035), int(W * .035); cm[H // 2 - h:H // 2 + h, W // 2 - w:W // 2 + w] = 1
    sets = [("Everything measured", np.ones((H, W))), ("Centre of k-space only", cm), ("Outer k-space only", 1 - cm)]
    ref = rss(k); fig, ax = plt.subplots(2, 3, figsize=(14, 8.6))
    for j, (t, m) in enumerate(sets):
        ax[0, j].imshow(klog(k * m, k), cmap="magma", vmin=0, vmax=klog(k).max()); ax[0, j].set_title(t, fontsize=17); ax[0, j].set_xticks([]); ax[0, j].set_yticks([]); [sp.set_visible(False) for sp in ax[0, j].spines.values()]
        im = rss(k * m); show(ax[1, j], im, ref.max() * .85 if j < 2 else np.percentile(im, 99.7) * 1.0)
    fig.text(.005, .70, "k-space\n(measured)", fontsize=15, rotation=90, va="center", ha="left"); fig.text(.005, .27, "image\n(inverse FT)", fontsize=15, rotation=90, va="center", ha="left")
    ax[1, 0].set_xlabel("the full picture", fontsize=15); ax[1, 1].set_xlabel("smooth: overall brightness / contrast", fontsize=15); ax[1, 2].set_xlabel("edges and fine detail only", fontsize=15)
    for a in ax[1]: a.xaxis.label.set_visible(True)
    fig.suptitle("k-space: every measurement is a spatial frequency of the image", fontsize=19); fig.tight_layout(rect=[.03, 0, 1, 1]); save(fig, "f15_kspace_concept")

def v_forward_model():
    """Forward model y = M F S x with real data: image -> coil images -> k-space -> mask -> zero-filled."""
    k = np.load(f"{D}/t2_kfull.npz")["k"]; C, H, W = k.shape; m4 = equi_mask(W, 4); c = 13; ci = np.abs(ifft2c(k[c])); ref = rss(k)
    pan = [("true image  x", ref, "g"), (f"seen by coil {c + 1}:  S·x", ci, "g"), ("its k-space:  F·S·x", klog(k[c:c + 1], k[c:c + 1]), "k"), ("keep every 4th line:  M·F·S·x", klog(k[c:c + 1] * m4, k[c:c + 1]), "k"), ("zero-filled  Aᴴy\n(aliased)", rss(k * m4), "g")]
    ops = ["× coil\nsensitivity", "Fourier\ntransform", "mask M", "inverse FT\n+ combine"]
    fig = plt.figure(figsize=(18, 4.2)); n = len(pan); gs = fig.add_gridspec(1, 2 * n - 1, width_ratios=sum([[1, .42] for _ in range(n - 1)], []) + [1])
    for i, (t, im, kind) in enumerate(pan):
        a = fig.add_subplot(gs[0, 2 * i]); a.imshow(im, cmap="magma" if kind == "k" else "gray", vmin=0, vmax=(im.max() if kind == "k" else (ci.max() * .9 if i == 1 else ref.max() * .85))); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=14)
        if i < n - 1:
            b = fig.add_subplot(gs[0, 2 * i + 1]); b.axis("off"); b.annotate("", xy=(1, .5), xytext=(0, .5), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=LINE)); b.text(.5, .62, ops[i], ha="center", va="bottom", fontsize=12.5)
    fig.suptitle("The measurement model:   y = M · F · S · x   (we observe y and must recover x)", fontsize=18, y=1.03); save(fig, "f17_forward_model")

def v_past_approaches():
    import textwrap
    d = load("t2", 8); si = int(d["si"]); zp = f"{D}/t2_zs_R8.npz"; zs = np.load(zp)["zs"][si] if os.path.exists(zp) else None; gt = d["target"][si]; vmax = gt.max() * .9
    cards = [("Compressed sensing", "2007", "Lustig et al. [11]", "Hand-made prior: images are sparse in a wavelet basis", "No training data, but slow and blocky", d["cs"][si], CSC),
             ("Supervised deep learning", "2018–20", "Hammernik [2], MoDL [14], E2E-VarNet [3]", "Learn the prior from many fully sampled scans", "Most accurate, but needs fully sampled references", d["sup"][si], COL["sup"]),
             ("Self-supervised (SSDU)", "2020", "Yaman et al. [4]", "Train on undersampled data only: hide part of it and predict it", "No references, but still needs a dataset", d["ssdu"][si], COL["ssdu"]),
             ("Zero-shot (ZS-SSL)", "2021", "Yaman et al. [5]", "Train a fresh network on ONE scan's own samples", "No dataset at all, but compute for every scan", zs, COL["zs"])]
    fig = plt.figure(figsize=(18, 8.4)); fig.text(.5, .975, "How accelerated MRI has been reconstructed  (thumbnails: our own results, 8× acceleration)", ha="center", va="top", fontsize=19)
    for j, (t, yr, ref, idea, note, im, c) in enumerate(cards):
        x0 = .02 + j * .245; fig.text(x0 + .115, .90, f"{t}\n{yr}", ha="center", va="center", fontsize=18, color=c, fontweight="bold")
        a = fig.add_axes([x0, .345, .23, .23 * 18 / 8.4]); a.set_xticks([]); a.set_yticks([])
        if im is not None: a.imshow(im, cmap="gray", vmin=0, vmax=vmax); a.text(.04, .04, f"{psnr(im, gt):.1f} dB", transform=a.transAxes, color="w", fontsize=15, va="bottom", fontweight="bold")
        else: a.text(.5, .5, "(zero-shot thumbnail:\nadded when fit finishes)", ha="center", va="center", fontsize=14, color=MUTED); a.set_facecolor(OFFC)
        for sp in a.spines.values(): sp.set_edgecolor(c); sp.set_linewidth(3)
        fig.text(x0, .305, textwrap.fill(idea, 27), fontsize=16, va="top"); fig.text(x0, .175, textwrap.fill(note, 30), fontsize=16, va="top", style="italic", color=MUTED); fig.text(x0, .055, textwrap.fill(ref, 38), fontsize=12.5, va="top", color=MUTED)
    save(fig, "f16_past_approaches")

ALL = {"kspace_concept": v_kspace_concept, "forward_model": v_forward_model, "past_approaches": v_past_approaches, "kspace_scan": v_kspace_scan, "aliasing": v_aliasing, "coils": v_coils, "ssdu_split": v_ssdu_split, "zs_split": v_zs_split, "ladder": v_ladder, "pipeline": v_pipeline,
       "recon_t2_R8": lambda: v_recon_grid("t2", 8), "recon_t2_R4": lambda: v_recon_grid("t2", 4), "recon_flair_R8": lambda: v_recon_grid("flair", 8), "recon_flair_R4": lambda: v_recon_grid("flair", 4),
       "slices_t2": lambda: v_slices_gif("t2", 8), "slices_flair": lambda: v_slices_gif("flair", 8), "flicker": lambda: v_flicker("t2", 8), "unroll": lambda: v_unroll("t2", 8),
       "zs_fit": lambda: v_zs_fit("t2", 8), "bars": v_results_bars, "pareto": v_pareto}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    for k, f in ALL.items():
        if a.only and k not in a.only: continue
        try: f()
        except Exception as e: print("FAILED", k, type(e).__name__, e)
