"""Final-report figures + tables (IEEE-sized, white background, print-safe).
Run from the project root:  source scripts/common.sh; $PY scripts/make_final_report_figs.py   (CPU only, ~1 min)
Reads results/v2, results/v3, presentation/data/*.npz.  Writes report/final/figs/*.png|pdf and report/final/tables/*.md
"""
import csv, os, collections, statistics as st
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

DARK = os.environ.get("DARK") == "1"      # DARK=1 -> black-background versions in report/final/figs_dark
BG, FG = ("black", "white") if DARK else ("white", "black")
FIGD = "figs_dark" if DARK else "figs"
OUT = "report/final"; os.makedirs(f"{OUT}/{FIGD}", exist_ok=True); os.makedirs(f"{OUT}/tables", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": FG, "xtick.color": FG, "ytick.color": FG, "legend.facecolor": BG, "legend.edgecolor": "#888888", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "figure.dpi": 100})
def TH(l, d): return d if DARK else l
COL = {"zero-filled": "#8a8a8a", "CS": "#CC9900", "SSDU": "#56B4E9", "zero-shot": "#009E73", "supervised": "#D55E00"}   # Okabe-Ito based
def save(fig, name):
    fig.savefig(f"{OUT}/{FIGD}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03); fig.savefig(f"{OUT}/{FIGD}/{name}.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig); print("wrote", name)

# ------------------------------------------------------------------ results loading (same sources as make_final_assets.py)
SRC = {"In-dist": ["results/v2/mid_R4.csv", "results/v2/mid_R8.csv", "results/v3/zs_id.csv", "results/v3/mm_id.csv"],
       "AXFLAIR": ["results/v3/cpu_shift_flair.csv", "results/v3/shift_flair.csv", "results/v3/mm_shift_flair.csv"],
       "Random mask": ["results/v3/cpu_mask_random.csv", "results/v3/mask_random.csv", "results/v3/mm_mask_random.csv"],
       "Gaussian mask": ["results/v3/cpu_mask_gaussian.csv", "results/v3/mask_gaussian.csv", "results/v3/mm_mask_gaussian.csv"]}
nm = lambda m: "zero-shot" if m == "zs" else {"zf": "zero-filled", "cs": "CS"}.get(m, "supervised" if "supervised" in m else "SSDU-mm4" if "mm4" in m else "SSDU")
D = collections.defaultdict(lambda: collections.defaultdict(dict))        # cond -> (R, method) -> {file: (psnr, ssim, nmse)}
for cond, fs in SRC.items():
    for f in fs:
        if not os.path.exists(f): continue
        for r in csv.DictReader(open(f)):
            k = (int(r["R"]), nm(r["method"]))
            D[cond][k].setdefault(r["file"], (float(r["psnr"]), float(r["ssim"]), float(r["nmse"])))
conds = list(SRC); M5 = ["zero-filled", "CS", "SSDU", "zero-shot", "supervised"]
def vals(c, R, m, i=0): return [v[i] for _, v in sorted(D[c][(R, m)].items())]
def mean(c, R, m, i=0): return st.mean(vals(c, R, m, i))

# ------------------------------------------------------------------ Table 1 (PSNR mean +- SD) and paired statistics
rows = ["| Condition | R | " + " | ".join(M5 + ["SSDU-mm4"]) + " |", "|---|---|" + "---|" * 6]
for c in conds:
    for R in (4, 8):
        best = max(M5, key=lambda m: mean(c, R, m)); cells = []
        for m in M5 + ["SSDU-mm4"]:
            s = f"{mean(c, R, m):.2f} ± {st.stdev(vals(c, R, m)):.2f}"; cells.append(f"**{s}**" if m == best else s)
        rows.append(f"| {c} | {R} | " + " | ".join(cells) + " |")
open(f"{OUT}/tables/table_psnr.md", "w").write("PSNR (dB), mean ± SD over the 6 test volumes. Bold = best per row.\n\n" + "\n".join(rows) + "\n")
srows = ["| Condition | R | " + " | ".join(M5 + ["SSDU-mm4"]) + " |", "|---|---|" + "---|" * 6]
for c in conds:
    for R in (4, 8):
        srows.append(f"| {c} | {R} | " + " | ".join(f"{mean(c, R, m, 1):.3f}" for m in M5 + ["SSDU-mm4"]) + " |")
open(f"{OUT}/tables/table_ssim.md", "w").write("SSIM, mean over 6 test volumes (supervised is trained with an SSIM loss, so its SSIM is inflated).\n\n" + "\n".join(srows) + "\n")

pairs = [("supervised", "zero-shot"), ("zero-shot", "SSDU"), ("zero-shot", "CS"), ("SSDU", "CS"), ("supervised", "SSDU")]
prow = ["| Condition | R | " + " | ".join(f"{a} − {b}" for a, b in pairs) + " |", "|---|---|" + "---|" * len(pairs)]
for c in conds:
    for R in (4, 8):
        cells = []
        for a, b in pairs:
            fa, fb = D[c][(R, a)], D[c][(R, b)]; d = [fa[f][0] - fb[f][0] for f in fa if f in fb]
            cells.append(f"{st.mean(d):+.2f} dB ({sum(x > 0 for x in d)}/{len(d)})")
        prow.append(f"| {c} | {R} | " + " | ".join(cells) + " |")
open(f"{OUT}/tables/table_paired.md", "w").write("Paired per-volume PSNR difference (mean, dB) and the number of volumes where the first method wins. n = 6 volumes, no significance test (too few volumes).\n\n" + "\n".join(prow) + "\n")

# timing
T = {}
for R in (4, 8):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(f"results/v3/timing/id_R{R}.csv")): d[nm(r["method"].replace("ckpt:", ""))].append((float(r["psnr"]), float(r["recon_seconds"]), float(r["prep_seconds"])))
    T[R] = {m: tuple(st.mean(x[i] for x in v) for i in range(3)) for m, v in d.items()}
trow = ["| R | Method | PSNR (dB) | Recon time / volume (s) |", "|---|---|---|---|"]
for R in (4, 8):
    for m in ["zero-filled", "CS", "SSDU", "supervised", "zero-shot"]:
        trow.append(f"| {R} | {m} | {T[R][m][0]:.2f} | {T[R][m][1]:.2f} |")
open(f"{OUT}/tables/table_timing.md", "w").write("Clean timing run (one process, one GPU, warm-up + CUDA sync, in-distribution, 6 volumes). ESPIRiT prep (about 12 s/volume) is excluded. The PSNR here is from the timing re-run (zero-shot was re-fitted: 32.03/30.53 dB vs 32.00/30.72 dB in the main matrix).\n\n" + "\n".join(trow) + "\n")

# ------------------------------------------------------------------ Fig 1: method overview (full width)
def fig_overview():
    fig, ax = plt.subplots(figsize=(7.16, 3.05)); ax.set_xlim(0, 100); ax.set_ylim(0, 43); ax.axis("off")
    def box(x, y, w, h, t, fc="#f2f2f2", fs=7, bold=False, ec=TH("#444", "#d0d0d0")):
        fc = {"#f2f2f2": "#2a2a2a", "#ececfa": "#2b2b5c", "#e0e0e0": "#4a4a4a", "#fde8cc": "#5c3a12", "#d9ecfb": "#123a5c"}[fc] if DARK else fc
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=.7))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.15)
    def arr(x0, y0, x1, y1): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=.8, color=TH("#333", "#d0d0d0")))
    y0, h = 31, 9
    box(0.5, y0, 15, h, "undersampled\nk-space $y$", "#ececfa"); arr(16.2, y0 + h / 2, 19, y0 + h / 2)
    box(19.3, y0, 11, h, "ESPIRiT\nmaps $S$", "#ececfa"); arr(30.9, y0 + h / 2, 33.6, y0 + h / 2)
    box(33.9, y0, 11, h, "$x_0=A^{H}y$", "#e0e0e0"); arr(45.5, y0 + h / 2, 48.3, y0 + h / 2)
    ax.add_patch(FancyBboxPatch((48.5, y0 - 2.2), 37.5, h + 4.4, boxstyle="round,pad=0.2,rounding_size=1.2", fc="none", ec=TH("#777", "#aaaaaa"), lw=.7, ls="--"))
    ax.text(67.2, y0 + h + 3.0, "repeated $T=8$ times, weights shared", ha="center", fontsize=6.5, color=TH("#444", "#cccccc"))
    box(50, y0, 15, h, "CNN prior\n$z=D_\\theta(x_t)$", "#fde8cc"); arr(65.4, y0 + h / 2, 68.6, y0 + h / 2)
    box(69, y0, 15.5, h, "data consistency\n$(A^HA+\\mu I)x=A^Hy+\\mu z$\n(6 CG steps)", "#d9ecfb", fs=6.3); arr(86.1, y0 + h / 2, 89, y0 + h / 2)
    box(89.2, y0, 10.3, h, "image $\\hat x$", "#ececfa")
    ax.text(50, 27.2, "Same network, three ways to train it (only the supervision changes)", ha="center", fontsize=7.5, fontweight="bold")
    def strip(x, y, w, roles):
        n = len(roles); cw = w / n
        for i, r in enumerate(roles):
            ax.add_patch(Rectangle((x + i * cw, y), cw * .8, 2.6, fc={"o": TH("#222", "#eeeeee"), "t": "#56B4E9", "l": "#E69F00", "g": "#9467bd", ".": TH("#e3e3e3", "#333333")}[r], ec="none"))
    base = list("o..." * 12)                                                    # acquired lines of a toy mask
    acq = [i for i, r in enumerate(base) if r == "o"]
    theta = list(base); lam = list(base); zs = list(base)
    for j, i in enumerate(acq):
        theta[i] = "l" if j in (1, 4, 6, 9, 11) else "t"; lam[i] = theta[i]
        zs[i] = "g" if j in (3, 8) else ("l" if j in (1, 5, 10) else "t")
    for k, (x, ttl, c, strp, l1, l2, l3) in enumerate([
        (0.5, "Supervised", COL["supervised"], base, "input: all acquired lines $\\Omega$", "loss: L1 + SSIM vs. true image", "needs fully sampled references"),
        (34.2, "SSDU (self-supervised)", COL["SSDU"], theta, "input: $\\Theta$ (blue, 60% of $\\Omega$)", "loss on held-out $\\Lambda$ (orange) only", "no references; one model per dataset"),
        (67.9, "Zero-shot (ZS-SSL)", COL["zero-shot"], zs, "new network per scan, $K{=}10$ splits", "loss on $\\Lambda_k$; stop on $\\Gamma$ (purple)", "no dataset; about 70 s per volume")]):
        ax.add_patch(FancyBboxPatch((x, 1), 31.6, 23.2, boxstyle="round,pad=0.2,rounding_size=1.2", fc=BG, ec=c, lw=1.2))
        ax.text(x + 15.8, 21.3, ttl, ha="center", fontsize=8, fontweight="bold", color=c)
        strip(x + 2.3, 16.3, 27, strp)
        for j, t in enumerate((l1, l2, l3)): ax.text(x + 1.3, 12.2 - j * 4.5, t, fontsize=6.6 if j < 2 else 6.2, color=FG if j < 2 else TH("#555", "#b0b0b0"), ha="left", va="center")
    ax.text(50.5, 0.0, "", fontsize=1)
    save(fig, "fig1_overview")

# ------------------------------------------------------------------ Fig 2: qualitative (full width)
def fig_recon():
    from scipy.ndimage import uniform_filter
    P = "presentation/data"; names = [("zf", "Zero-filled"), ("cs", "CS"), ("ssdu", "SSDU"), ("zs", "Zero-shot"), ("sup", "Supervised")]
    cols = {"zf": COL["zero-filled"], "cs": COL["CS"], "ssdu": COL["SSDU"], "zs": COL["zero-shot"], "sup": COL["supervised"]}
    psnr = lambda p, t: 10 * np.log10(t.max() ** 2 / np.mean((t - p) ** 2))
    fig, ax = plt.subplots(6, 6, figsize=(7.16, 7.3), gridspec_kw=dict(wspace=.02, hspace=.03))
    for blk, (tag, lab) in enumerate([("t2", "AXT2\n(seen contrast)"), ("flair", "AXFLAIR\n(unseen contrast)")]):
        d = dict(np.load(f"{P}/{tag}_R8.npz")); d["zs"] = np.load(f"{P}/{tag}_zs_R8.npz")["zs"]; si = int(d["si"]); gt = d["target"][si]; vmax = gt.max() * .9
        H, W = gt.shape; s_ = int(H * .20)
        # ROI = window with the largest mean error averaged over all methods except zero-filled (not tuned to any one method)
        E = np.mean([np.abs(d[k][si] - gt) for k in ("cs", "ssdu", "zs", "sup")], axis=0); sm = uniform_filter(E, s_, mode="constant")
        cy, cx = np.unravel_index(np.argmax(sm[s_ // 2:H - s_ // 2, s_ // 2:W - s_ // 2]), (H - s_, W - s_)); y0, x0 = cy, cx
        r0 = 3 * blk
        for a in (ax[r0, 0],): a.imshow(gt, cmap="gray", vmin=0, vmax=vmax)
        ax[r0, 0].add_patch(Rectangle((x0, y0), s_, s_, fill=False, ec="#00e676", lw=1.0))
        ax[r0 + 1, 0].axis("off"); ax[r0 + 1, 0].text(.5, .5, f"{lab}\n$R=8$\n\nmiddle row: |error|\n(brighter = worse)", ha="center", va="center", fontsize=6.6, transform=ax[r0 + 1, 0].transAxes)
        ax[r0 + 2, 0].imshow(gt[y0:y0 + s_, x0:x0 + s_], cmap="gray", vmin=0, vmax=vmax); ax[r0 + 2, 0].set_title("") 
        ax[r0 + 2, 0].text(.04, .04, "zoom of truth", transform=ax[r0 + 2, 0].transAxes, color="white", fontsize=5.8, va="bottom", bbox=dict(fc="black", ec="none", alpha=.6, pad=1))
        for j, (k, t) in enumerate(names, 1):
            im = d[k][si]; err = np.abs(im - gt); p = psnr(im, gt)
            ax[r0, j].imshow(im, cmap="gray", vmin=0, vmax=vmax); ax[r0 + 1, j].imshow(err, cmap="inferno", vmin=0, vmax=vmax * .35)
            ax[r0 + 2, j].imshow(err[y0:y0 + s_, x0:x0 + s_], cmap="inferno", vmin=0, vmax=vmax * .35)
            ax[r0, j].add_patch(Rectangle((x0, y0), s_, s_, fill=False, ec="#00e676", lw=1.0))
            ax[r0 + 1, j].add_patch(Rectangle((x0, y0), s_, s_, fill=False, ec="#00e676", lw=1.0))
            if blk == 0: ax[r0, j].set_title(t, fontsize=7.5, color=cols[k], fontweight="bold")
            ax[r0, j].text(.04, .96, f"{p:.1f} dB", transform=ax[r0, j].transAxes, color="white", fontsize=7, fontweight="bold", va="top")
            ax[r0 + 2, j].text(.04, .04, f"ROI err. {np.sqrt(np.mean(err[y0:y0 + s_, x0:x0 + s_] ** 2)) / gt.max():.3f}", transform=ax[r0 + 2, j].transAxes, color="white", fontsize=5.8, va="bottom", bbox=dict(fc="black", ec="none", alpha=.6, pad=1))
    ax[0, 0].set_title("Fully sampled", fontsize=7.5)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    for a in ax.ravel():
        for sp in a.spines.values(): sp.set_visible(False)
    save(fig, "fig2_recon_R8")

# ------------------------------------------------------------------ Fig 3: PSNR across all 8 conditions (full width)
def fig_matrix():
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.35), sharey=True); w = .16
    for a, R in zip(axs, (4, 8)):
        for i, m in enumerate(M5):
            xs = np.arange(len(conds)) + (i - 2) * w; mu = [mean(c, R, m) for c in conds]
            a.bar(xs, mu, w * .92, color=COL[m], label=m, lw=0)
            for x_, c in zip(xs, conds): a.scatter([x_] * 6, vals(c, R, m), s=3, color=FG, alpha=.45, lw=0, zorder=3)
        a.set_xticks(range(len(conds))); a.set_xticklabels(conds); a.set_title(f"$R={R}$", loc="left", fontweight="bold"); a.set_ylim(22, 39.5); a.grid(axis="y", lw=.3, alpha=.5); a.set_axisbelow(True)
    axs[0].set_ylabel("PSNR (dB)"); axs[0].legend(ncol=3, loc="upper left", frameon=False, fontsize=6.5, columnspacing=.9, handlelength=1)
    fig.tight_layout(w_pad=1); save(fig, "fig3_psnr_matrix")

# ------------------------------------------------------------------ Fig 4: accuracy vs time (column)
def fig_time():
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=False)
    for a, R in zip(axs, (4, 8)):
        for m in ["zero-filled", "CS", "SSDU", "supervised", "zero-shot"]:
            t, p = T[R][m][1], T[R][m][0]; a.scatter(t, p, s=26, color=COL[m], zorder=3, lw=0);
        a.set_xscale("log"); a.set_xlim(.006, 300); a.set_title(f"$R={R}$", fontsize=7.5, loc="left"); a.set_xlabel("recon time / volume (s)"); a.grid(lw=.3, alpha=.5)
        for m, (dx, dy, ha) in {"zero-filled": (1.5, 0, "left"), "CS": (1.5, -.3, "left"), "SSDU": (1.5, -.6, "left"), "supervised": (1.5, .4, "left"), "zero-shot": (1, -.9, "center")}.items():
            t, p = T[R][m][1], T[R][m][0]; a.annotate({"zero-filled": "ZF", "supervised": "Sup."}.get(m, m), (t, p), (t * dx, p + dy), fontsize=5.8, ha=ha, va="center", color=COL[m] if m != "CS" else "#8a6a00")
    axs[0].set_ylabel("PSNR (dB)"); fig.tight_layout(w_pad=.6); save(fig, "fig4_accuracy_vs_time")

# ------------------------------------------------------------------ Fig 5: cost of removing supervision (column)
def fig_gap():
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True); w = .27
    for a, R in zip(axs, (4, 8)):
        for i, (m, ls) in enumerate([("zero-shot", COL["zero-shot"]), ("SSDU", COL["SSDU"]), ("CS", COL["CS"])]):
            g = [mean(c, R, "supervised") - mean(c, R, m) for c in conds]; a.bar(np.arange(4) + (i - 1) * w, g, w * .92, color=ls, label=("vs. " + m), lw=0)
        a.set_xticks(range(4)); a.set_xticklabels(["ID", "FLAIR", "Rand.", "Gauss."], fontsize=6.5); a.set_title(f"$R={R}$", loc="left", fontsize=7.5); a.grid(axis="y", lw=.3, alpha=.5); a.set_axisbelow(True)
    axs[0].set_ylim(0, 5.6); axs[0].set_ylim(0, 5.6); axs[0].set_ylabel("supervised minus method (dB)"); axs[1].legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1); fig.tight_layout(w_pad=.6); save(fig, "fig5_supervision_gap")

fig_overview(); fig_recon(); fig_matrix(); fig_time(); fig_gap()
print(open(f"{OUT}/tables/table_psnr.md").read()); print(open(f"{OUT}/tables/table_paired.md").read())
