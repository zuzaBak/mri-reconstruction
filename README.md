# Faster MRI Without Reference Images
### How much supervision does accelerated MR reconstruction really need?

Zero-shot, self-supervised and supervised physics-driven deep learning compared on **one shared network**, fastMRI brain data, 4x and 8x acceleration.

*Zuzanna Bak, ECE-GY 6123 Image and Video Processing, NYU Tandon, Fall 2026. Mentor: Haoyang Pei (NYU Grossman, Center for Biomedical Imaging).*

<p align="center"><img src="presentation/out_dark/readme/g12_zeroshot_fitting_t2_R8.gif" width="880" alt="A fresh network learning to reconstruct a single scan (zero-shot)"></p>
<p align="center"><sub>Zero-shot learning: a brand-new network fitting one scan's own measurements (left to right: reconstruction improving over epochs, with its loss curve).</sub></p>

---

## The idea in one minute

An MRI scanner measures **k-space** (spatial frequencies), not pixels. To scan faster it keeps only about 1 line in R. The inverse Fourier transform of the missing-line data is full of aliasing ghosts, so the image has to be *reconstructed*. Deep networks do this best when they are trained against fully sampled images, but those are often impossible to get.

So we ask a controlled question: **if the network is held fixed and only the supervision changes, how much accuracy is lost as supervision is removed, and does the ranking survive a change of contrast or sampling mask?**

<p align="center"><img src="presentation/out_dark/readme/g1_kspace_scan.gif" width="880" alt="k-space being acquired line by line while the image forms"></p>
<p align="center"><img src="presentation/out_dark/readme/g2_aliasing_vs_R.gif" width="880" alt="Aliasing gets worse as the acceleration factor R grows"></p>
<p align="center"><sub>Top: k-space acquired line by line while the image forms (real multi-coil data). Bottom: the zero-filled image gets worse as acceleration R grows.</sub></p>

### One network, three ways to train it

<p align="center"><img src="report/final/figs_dark/fig1_overview.png" width="880" alt="Method overview"></p>

| Rung | Supervision it needs | Idea |
|---|---|---|
| Compressed sensing (CS-SENSE) | none, solved per scan | hand-made wavelet sparsity prior |
| **Supervised** | fully sampled reference images | loss against the true image |
| **SSDU** (Yaman 2020) | undersampled data only, a dataset of it | hide some measured k-space lines, predict them |
| **Zero-shot** (Yaman 2021) | one scan, no dataset | train a fresh network from scratch on that scan's own samples |

The shared backbone is a MoDL-style unrolled network: 8 unrolls of a learned CNN prior plus a conjugate-gradient data-consistency step that always respects the measured k-space, with fixed ESPIRiT coil sensitivity maps. 113k parameters.

### Loss function used in each setup

All learned methods share the same network; only the loss (and what the network is allowed to see) changes. Here $\hat x$ is the network output, $x_{ref}$ the fully sampled image, $y$ the measured k-space, $A$ the forward operator (mask, Fourier transform, coil maps), $\Omega$ the acquired samples, $\Theta$ the samples shown to the network and $\Lambda$ the held-out samples scored by the loss.

| Method | Training loss | Computed on | Reference image needed? | Model selection / stopping |
|---|---|---|---|---|
| Zero-filled | none (inverse FFT) | n/a | no | n/a |
| CS-SENSE | $\min_x \tfrac12\lVert Ax-y\rVert_2^2 + \lambda\lVert\Psi x\rVert_1$, solved per scan (not trained) | measured k-space, wavelet coefficients | no | $\lambda$ tuned on 8 validation volumes (1e-3 at 4x, 3e-3 at 8x) |
| **Supervised** | $\lVert\,\lvert\hat x\rvert-x_{ref}\rVert_1 + \big(1-\mathrm{SSIM}(\lvert\hat x\rvert,x_{ref})\big)$ | magnitude images, SSIM window 7 | **yes** | same loss on the validation set (with references) |
| **SSDU** | $\dfrac{\lVert A\hat x-y\rVert_{2}}{\lVert y\rVert_{2}}+\dfrac{\lVert A\hat x-y\rVert_{1}}{\lVert y\rVert_{1}}$, both restricted to $\Lambda$; network sees $\Theta$ only (60/40 split of $\Omega$, redrawn every step) | held-out measured k-space samples | no | same k-space loss on the validation set with fixed random splits |
| SSDU, multi-mask (4) | the SSDU loss averaged over 4 independent $\Theta/\Lambda$ splits per slice | held-out measured k-space samples | no | as SSDU |
| **Zero-shot** | the same normalised L2 + L1 k-space loss as SSDU, $\dfrac{\lVert A\hat x-y\rVert_{2}}{\lVert y\rVert_{2}}+\dfrac{\lVert A\hat x-y\rVert_{1}}{\lVert y\rVert_{1}}$ on $\Lambda_k$, averaged over $K=10$ splits $(\Theta_k,\Lambda_k)$ of one scan's samples; a fresh network is fitted to that scan | held-out measured k-space samples of that scan | no | early stopping on the same loss over a separate 20% validation set $\Gamma$ of the scan (patience 20, at most 100 epochs) |

Training settings: supervised and SSDU use Adam, learning rate 3e-4, 30 epochs, one slice per step; zero-shot uses Adam, learning rate 1e-3. The k-space loss uses non-squared norms, each normalised by the norm of the measured data on the same samples, as in SSDU. Code: [`mrrecon/losses.py`](mrrecon/losses.py), [`mrrecon/selfsup.py`](mrrecon/selfsup.py).

<p align="center"><img src="presentation/out_dark/readme/g11_unrolled_iterations_t2_R8.gif" width="880" alt="Inside the unrolled network, iteration by iteration"></p>
<p align="center"><img src="presentation/out_dark/readme/g4_ssdu_split.gif" width="880" alt="SSDU splitting acquired lines into input and held-out sets"></p>
<p align="center"><sub>Top: the image sharpening iteration by iteration inside the unrolled network. Bottom: SSDU hides part of the acquired lines (orange) and scores the prediction there.</sub></p>

---

## Results

Test setup: 6 held-out volumes per condition, **8 conditions** = {same contrast, held-out contrast AXFLAIR, unseen random mask, unseen Gaussian mask} x {4x, 8x}. The AXFLAIR volumes were never used for training or validation.

<p align="center"><img src="report/final/figs_dark/fig3_psnr_matrix.png" width="880" alt="PSNR across all conditions"></p>

PSNR in dB, mean over 6 volumes (full table with standard deviations in [`report/final/tables/table_psnr.md`](report/final/tables/table_psnr.md)):

| Condition | R | zero-filled | CS | SSDU | zero-shot | supervised |
|---|---|---|---|---|---|---|
| Same contrast | 4 | 27.33 | 30.23 | 31.29 | 32.00 | **34.23** |
| Same contrast | 8 | 24.44 | 28.38 | 29.25 | 30.72 | **30.82** |
| New contrast (AXFLAIR) | 4 | 27.24 | 28.65 | 28.93 | 29.51 | **31.20** |
| New contrast (AXFLAIR) | 8 | 25.99 | 28.00 | 27.84 | 28.53 | **29.42** |
| Random mask | 4 | 27.27 | 29.98 | 31.14 | 31.93 | **33.47** |
| Random mask | 8 | 24.61 | 28.07 | 28.79 | 29.84 | **30.00** |
| Gaussian mask | 4 | 28.43 | 31.19 | 31.72 | 32.72 | **35.37** |
| Gaussian mask | 8 | 24.89 | 29.41 | 30.21 | 31.62 | **32.08** |

**Findings**
1. Supervised is best everywhere, and **zero-shot is the best method that uses no reference images in all 8 conditions**.
2. Removing supervision costs **1.5 to 2.7 dB at 4x but only 0.1 to 0.9 dB at 8x**; at 8x on the training contrast zero-shot is on par with supervised.
3. SSDU beats CS on the training contrast, but not reliably under the contrast shift (27.84 vs 28.00 dB at 8x).
4. The new contrast costs every learned method about 1.4 to 3.0 dB but does not erode the supervised lead.
5. The price of zero-shot is time: about **70 s per volume**, against 0.19 s for a trained network and 1.06 s for CS (timed on one GPU, in-distribution).

<p align="center">
  <img src="report/final/figs_dark/fig4_accuracy_vs_time.png" width="435" alt="Accuracy against reconstruction time">
  <img src="report/final/figs_dark/fig5_supervision_gap.png" width="435" alt="Gap between supervised and the other methods">
</p>

### Reconstructions with zoomed error maps (8x)

<p align="center"><img src="presentation/out_dark/readme/g10_flicker_t2_R8.gif" width="560" alt="Flicker between the fully sampled image and each reconstruction at 8x"></p>
<p align="center"><sub>Flicker between the fully sampled truth and each method (zero-filled, CS, SSDU, zero-shot, supervised) at 8x acceleration.</sub></p>

<p align="center"><img src="report/final/figs_dark/fig2_recon_R8.png" width="880" alt="Reconstructions, error maps and zoomed error maps for AXT2 and AXFLAIR"></p>
<p align="center"><sub>Top block: a slice from the training contrast. Bottom block: AXFLAIR, a contrast never seen in training. Green box = automatically chosen region of largest mean error, zoomed in the bottom row of each block.</sub></p>

<p align="center">
  <img src="presentation/out_dark/readme/g9_slices_t2_R8.gif" width="880" alt="Scrolling through all slices of a test volume at 8x">
</p>
<p align="center"><sub>Scrolling through every slice of a test volume at 8x (per-slice dB shown).</sub></p>

### Honest caveats
- 6 test volumes per condition and a single training seed for the main table; extra seeds and a larger backbone move results by about 0.2 to 0.5 dB, so **differences under about 0.5 dB are not meaningful**.
- Small network (113k parameters) and small training set (30 volumes), so absolute PSNR is below published fastMRI numbers. The supervised "ceiling" is our own model on the shared backbone, not the released E2E-VarNet, and SSDU is our own implementation.
- SSIM favours the supervised model because it is trained with an SSIM loss; compare methods by PSNR.
- Retrospective undersampling of fully sampled data; the contrast shift is moderate (same scanner family).
- The data-scaling sweep (10 and 20 training volumes) was trained but never evaluated, so there are no results for it.

---

## Repository layout

| Path | What |
|---|---|
| `mrrecon/` | library: data loading, ESPIRiT, masks, SENSE operators, metrics, CS baseline, unrolled network, SSDU and zero-shot |
| `train.py`, `evaluate.py` | training (`--mode supervised\|ssdu`) and evaluation (`zf`, `cs`, `ckpt:<path>`, `zs`) |
| `scripts/` | Slurm drivers for every experiment and `make_final_report_figs.py` (all final figures and tables) |
| `results/` | per-volume result CSVs (`v2/` same contrast, `v3/` shift, masks, zero-shot, timing, scaled backbone, seeds) |
| `runs/*/best.pt`, `log.json` | trained checkpoints (about 0.5 MB each) and training logs |
| `report/` | final figures (`final/figs_dark/`), result tables, reference list |
| `*.pdf` | project proposal and midterm report |
| `presentation/` | slides (`deck_dark.html`, open in a browser), talk script, slide builders; figures and GIFs in `presentation/out_dark/` |
| `tests/` | unit tests and an end-to-end test on synthetic data |

## Reproduce

```bash
# figures and tables from the stored result CSVs (CPU, about 1 min)
source scripts/common.sh; $PY scripts/make_final_report_figs.py        # white figures -> report/final/figs
DARK=1 $PY scripts/make_final_report_figs.py                         # black figures -> report/final/figs_dark

# train and evaluate (GPU; paths in scripts/common.sh are cluster-specific, edit them)
python train.py --mode supervised --R 8
python train.py --mode ssdu --R 8
python evaluate.py --methods zf cs ckpt:runs/ssdu_R8/best.pt zs --R 8 --split test_id --out out.csv
```

**Data.** fastMRI brain multi-coil data (<https://fastmri.med.nyu.edu/>) is not included and cannot be redistributed; request it from NYU. The qualitative figure scripts additionally need arrays dumped from that data, which are not in the repo, so the figures are provided as images.

## References
Key papers: Hammernik et al., *Physics-driven deep learning for computational MRI* (IEEE SPM 2023); Aggarwal et al., *MoDL* (IEEE TMI 2019); Yaman et al., *Self-supervised learning of physics-guided reconstruction neural networks without fully sampled reference data* (MRM 2020); Yaman et al., *Zero-shot self-supervised learning for MRI reconstruction* (2021); Uecker et al., *ESPIRiT* (MRM 2014); Lustig et al., *Sparse MRI* (MRM 2007); Zbontar et al., *fastMRI* (2018); Wang et al., *Benchmarking self-supervised learning methods for accelerated MRI reconstruction* (2025). The full IEEE-style list is in [`report/REFERENCES.md`](report/REFERENCES.md).

## Acknowledgment
LLM assistance was used for code development support, figure scripting and polishing of the text; all experiments were run and checked by the author.
