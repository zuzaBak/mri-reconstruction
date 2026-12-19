"""Final-report assets: robustness table + figure from results/v2 (in-dist) and results/v3 (shift, masks, zero-shot if present).
Run: source scripts/common.sh; $PY scripts/make_final_assets.py   (CPU only)"""
import csv, os, glob, collections, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("report/figs", exist_ok=True); os.makedirs("report/tables", exist_ok=True)
SRC = {"In-dist (equispaced)": ["results/v2/mid_R4.csv", "results/v2/mid_R8.csv", "results/v3/zs_id.csv", "results/v3/mm_id.csv"],
       "AXFLAIR (new contrast)": ["results/v3/cpu_shift_flair.csv", "results/v3/shift_flair.csv", "results/v3/mm_shift_flair.csv"],
       "Random mask": ["results/v3/cpu_mask_random.csv", "results/v3/mask_random.csv", "results/v3/mm_mask_random.csv"],
       "Gaussian mask": ["results/v3/cpu_mask_gaussian.csv", "results/v3/mask_gaussian.csv", "results/v3/mm_mask_gaussian.csv"]}
name = lambda m: "zero-shot" if m == "zs" else {"zf": "zero-filled", "cs": "CS"}.get(m, "supervised" if "supervised" in m else "SSDU-mm4" if "mm4" in m else "SSDU")
D = collections.defaultdict(lambda: collections.defaultdict(list))   # cond -> (R,method) -> [(psnr,ssim,sec)]
for cond, fs in SRC.items():
    seen = set()
    for f in fs:
        if not os.path.exists(f): continue
        for r in csv.DictReader(open(f)):
            k = (r["R"], name(r["method"]), r["file"])
            if k in seen: continue                 # CPU run and GPU run duplicates: keep first
            seen.add(k); D[cond][(int(r["R"]), name(r["method"]))].append((float(r["psnr"]), float(r["ssim"]), float(r["recon_seconds"])))
M = ["zero-filled", "CS", "SSDU", "SSDU-mm4", "supervised", "zero-shot"]
rows = ["| Condition | R | " + " | ".join(M) + " |", "|---|---|" + "---|" * len(M)]
for cond in D:
    for R in (4, 8):
        c = [f"{st.mean(x[0] for x in D[cond][(R, m)]):.2f} / {st.mean(x[1] for x in D[cond][(R, m)]):.3f}" if D[cond].get((R, m)) else "n/a" for m in M]
        rows.append(f"| {cond} | {R} | " + " | ".join(c) + " |")
open("report/tables/robustness_psnr_ssim.md", "w").write("PSNR (dB) / SSIM, mean over 6 test volumes\n\n" + "\n".join(rows) + "\n"); print("\n".join(rows))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for a, R in zip(ax, (4, 8)):
    ms = [m for m in M if any(D[c].get((R, m)) for c in D)]
    for i, m in enumerate(ms):
        a.bar([j + i * .8 / len(ms) for j in range(len(D))], [st.mean(x[0] for x in D[c][(R, m)]) if D[c].get((R, m)) else 0 for c in D], .8 / len(ms), label=m)
    a.set_xticks([j + .4 for j in range(len(D))]); a.set_xticklabels([c.split(" (")[0] for c in D], rotation=15, fontsize=8); a.set_title(f"R={R}"); a.set_ylim(22, None)
ax[0].set_ylabel("PSNR (dB)"); ax[1].legend(fontsize=7); plt.tight_layout(); plt.savefig("report/figs/robustness_psnr.png", dpi=200)
