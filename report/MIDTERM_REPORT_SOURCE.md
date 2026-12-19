# MIDTERM REPORT SOURCE: Zero-Shot and Self-Supervised Physics-Driven Deep Learning for Accelerated MR Image Reconstruction

> **How to use this file.** It is the complete source material for the ECE-GY 6123 midterm report. Feed it to Claude Science (or any LaTeX tool) to produce Overleaf code.
> - Target format: **IEEE two-column (`IEEEtran`, conference style), 3–5 pages**, including figures and references. This is the course requirement.
> - Section order is fixed by the course guidelines: title and team, abstract, overview, accomplishments (several subsections), results, remaining work, references.
> - Everything in §1–§9 is real and verified against `PROGRESS.md`, the code, and `results/v2/`. Nothing is invented. Items that are **not done yet** are marked so, and the report should say so plainly.
> - Figure PNGs are in `report/figs/` (see §10 for captions, placement and a page budget). Tables are in `report/tables/`.
> - Reference numbers [1]–[13] match the proposal. [14]–[16] were added for the midterm and should be double-checked in IEEE style before submission.
> - The course checks submissions for plagiarism. Write in your own words and do not paste text from the proposal verbatim. Paraphrase the background.

---

## 0. Rubric checklist (what the grader looks for, 3 pts)

| Rubric item | How this source covers it |
|---|---|
| Organization: all recommended elements, methods and results complete and well explained (2 pt) | §1–§9 follow the required section list exactly |
| English correctness (1 pt) | Proof-read the generated LaTeX |
| Graphic support (1 pt) | 8 figures + 3 tables planned (§10); use at least 6 in 5 pages |
| References: correct IEEE format, cited in text (1 pt) | §9; cite [n] in the body for every method |
| Project content (10 pt) | The project compares several approaches under one backbone (CS, supervised, SSDU, later zero-shot); the report must give clear technical descriptions of each method |

---

## 1. Title and team

**Title:** Zero-Shot and Self-Supervised Physics-Driven Deep Learning for Accelerated MR Image Reconstruction: Midterm Report

**Team:** Zuzanna Bak (single-person team), Dept. of Electrical and Computer Engineering, NYU Tandon School of Engineering.
**Course:** ECE-GY 6123 Image and Video Processing, Fall 2026. **Instructor:** Dr. Amir Khalilian-Gourtani.
**Project mentor:** Haoyang Pei, Center for Biomedical Imaging, NYU Grossman School of Medicine, and Dept. of ECE, NYU Tandon.
**Date:** November 18, 2026.

---

## 2. Abstract (draft, ~190 words; adjust once the remaining results arrive)

Accelerated MRI shortens scans by acquiring fewer k-space samples, which causes aliasing that reconstruction algorithms must remove. Physics-driven deep networks that unroll the multi-coil forward model give the best accuracy, but they are usually trained with fully sampled references that are often unavailable. We study how much accuracy is lost as supervision is removed, using a single unrolled network (8 unrolls, 113k parameters) trained under different regimes on multi-coil fastMRI brain data at 4× and 8× acceleration. So far we have built the data pipeline (ESPIRiT sensitivity maps, Cartesian masks, NMSE/PSNR/SSIM harness), an ℓ1-wavelet compressed-sensing reference, a supervised model, and a dataset-level self-supervised model trained with SSDU. On 6 held-out volumes at R=4, PSNR is 27.3 dB for zero-filled, 30.2 dB for CS, 31.3 dB for SSDU and 34.2 dB for the supervised model. At R=8 the values are 24.4, 28.4, 29.3 and 30.8 dB. SSDU beats CS in PSNR on every test volume but trails supervised training by 1.6–2.9 dB and by a wide margin in SSIM. A zero-shot, scan-specific method is implemented but not yet evaluated. It is the next step, followed by distribution-shift experiments (held-out contrast and unseen mask).

---

## 3. Overview of the project

**Problem.** Multi-coil accelerated MRI is modelled as `y = A x + n`, with `A = M F S` (sampling mask M, Fourier transform F, coil sensitivities S). Reconstruction solves `min_x ||A x − y||² + λ R(x)`.

**Idea of the project.** Build a "ladder of decreasing supervision" on one shared unrolled backbone, so the only thing that changes between rungs is *how it is trained*:

| Rung | Supervision | Status at midterm |
|---|---|---|
| ℓ1-wavelet CS-SENSE [12] | none (non-learned, solved per scan) | **done** |
| Supervised unrolled net (ceiling) [3], [4] | fully sampled references | **done** |
| SSDU [5] | undersampled data of the training set only | **done** (single-mask) |
| Multi-mask SSDU [7] | same, several splits per scan | optional, not run |
| Zero-shot SSL [6] | a single undersampled scan, no training set | **implemented, not yet evaluated** |

**Research question.** Under distribution shift (held-out MR contrast, then a sampling mask never seen in training), at what point do scan-specific methods overtake dataset-trained ones, and at what cost in per-scan reconstruction time?

**Subtasks and owner.** Single-person project, so Zuzanna Bak owns every subtask. Planned subtasks map to the proposal's Table II:

| # | Subtask | Status |
|---|---|---|
| 1 | Literature review, proposal | done |
| 2 | Data pipeline and evaluation harness | done |
| 3 | Reference points (zero-filled, CS, supervised) | done |
| 4 | Dataset-level self-supervision (SSDU) | done; multi-mask variant optional, not run |
| 5 | Midterm report | this document |
| 6 | Zero-shot arm | implemented; per-scan fits not run |
| 7 | Distribution-shift experiments | not started |
| 8–10 | Final evaluation, presentation (Dec 16), final report (Dec 19) | not started |

---

## 4. Accomplishments: Literature review (short subsection)

Cover in 1 short paragraph plus the supervision-ladder framing (optionally a compact table, from the proposal's Table I):

- Physics-driven deep learning and unrolling [1], [3], [4]; the variational network learns the regularizer and, in E2E-VarNet [4], also estimates sensitivity maps.
- Self-supervised training without references: SSDU [5] splits acquired samples Ω into Θ ∪ Λ, imposes data consistency on Θ and computes the loss on Λ. Multi-mask SSDU [7] draws several splits per scan for high acceleration. Hybrid self-supervised/supervised learning [8] comes from the mentor's group.
- Zero-shot SSL [6] trains on one scan with a three-way split (train / loss / early-stopping) and so needs no dataset.
- Interpretable and noise-adaptive unrolled variants [9], [10] are context only.
- **Gap.** SSIBench [13] compares 21 self-supervised methods across seven MRI scenarios but excludes per-image training, so scan-specific methods are not on the standard footing. This project places zero-shot reconstruction alongside the trained ones, adding a distribution-shift view and a per-scan time view.

---

## 5. Accomplishments: Data and pipeline (subtask 2)

### 5.1 Dataset
- **fastMRI multi-coil brain** raw k-space [2], obtained through the NYU application. Retrospective undersampling is used throughout, so a fully sampled reference always exists for evaluation.
- Downloaded training batch 0 (99 GB archive) and extracted a **50-volume subset** (20 GB): 22 AXT2, 22 AXT1POST, 6 AXFLAIR. Volumes have 14–16 slices and 4–20 physical coils.
- **Splits** (random seed 0, frozen in `splits.json`):

| Split | Volumes | Contrast | Slices (all) | Purpose |
|---|---|---|---|---|
| train | 30 | 15 AXT2 + 15 AXT1POST | 478 → **358 used** | training |
| val | 8 | 4 AXT2 + 4 AXT1POST | 126 → **94 used** | model selection, CS λ sweep |
| test_id | 6 | 3 AXT2 + 3 AXT1POST | 94 | in-distribution test (midterm results) |
| test_shift | 6 | AXFLAIR only | 96 | **held-out contrast**, test only (never trained on) |

  "Used" = after skipping the 2 outermost slices at each end of every volume, which are almost pure noise and make SENSE ill-conditioned. Evaluation uses the same rule.
- **Deviation from the proposal:** the proposal planned 12 frozen test volumes. We froze 6 in-distribution and 6 held-out-contrast (AXFLAIR). The held-out contrast is placed only in the test set so that the shift experiment needs no retraining, as planned.
- Figures: `fig_dataset_splits.png`, `fig_contrasts.png`.

### 5.2 Preprocessing pipeline (per slice)
1. Crop the readout (fully sampled) axis to 320 in the hybrid domain; target size is 320×320.
2. Apply a retrospective Cartesian mask along the phase-encode axis (readout fully sampled).
3. SVD coil compression to **8 virtual coils**.
4. **ESPIRiT** [11] sensitivity maps from the fully sampled ACS band of the *undersampled* data (no fully sampled information leaks into the maps).
5. Normalise by `max|Aᴴy|`.
6. Target = root-sum-of-squares (RSS) image of the fully sampled k-space, centre-cropped to 320×320.

**Masks** (fastMRI convention, fully sampled centre band always kept):
- Equispaced: R=4 keeps 80/320 lines (8% ACS), R=8 keeps 39/320 lines (4% ACS). **Used for training and the midterm tests.**
- Random-line and variable-density Gaussian masks are implemented as the **"unseen mask"** for the shift experiment (subtask 7.2).
- Each test volume gets one mask, deterministic per file/R/kind, as in a real scan. Training draws a fresh random equispaced offset each time.
- Figures: `fig_kspace_masks.png`, `fig_espirit_maps.png`.

### 5.3 Metrics and harness
NMSE and PSNR over the stacked volume and SSIM averaged over slices (window 7, data range = volume maximum), all on magnitude images as in the fastMRI evaluation. Per-volume reconstruction wall-clock time is logged separately from data-preparation time. Testing: 17 unit tests for the pipeline plus an end-to-end test on synthetic data pass.

---

## 6. Accomplishments: Methods implemented (subtasks 3, 4)

### 6.1 Zero-filled baseline
`|Aᴴ y|`, the SENSE-combined inverse FFT of the zero-filled k-space. Shows the aliasing the other methods must remove.

### 6.2 Non-learned floor: ℓ1-wavelet CS-SENSE [12]
`min_x ½||A x − y||² + λ||Ψx||₁`, with Ψ an orthonormal 3-level Haar wavelet (detail bands only), solved with 100 FISTA iterations [14] and random circular shifts in the proximal step (cycle spinning) to suppress Haar blocking. λ is relative to normalised data and was **swept on 8 validation volumes** (grid 1e-3 to 3e-2). Best λ: **1e-3 at R=4, 3e-3 at R=8** (Table 1; `fig_cs_sweep.png`).

Validation sweep (mean PSNR dB / SSIM):

| λ | R=4 | R=8 |
|---|---|---|
| 1e-3 | **32.93 / 0.685** | 28.26 / 0.632 |
| 3e-3 | 32.55 / 0.660 | **28.36 / 0.635** |
| 1e-2 | 31.45 / 0.620 | 27.50 / 0.622 |
| 3e-2 | 29.89 / 0.590 | 26.44 / 0.613 |

### 6.3 Shared unrolled backbone (used by every learned arm)
MoDL-style [3], [15], 8 unrolls. Each unroll applies a shared 5-layer residual CNN regularizer (64 channels, real/imag as 2 channels, **113k parameters in total**), then solves the data-consistency problem `(AᴴA + μI) x = Aᴴy + μ z` with 6 differentiable conjugate-gradient iterations (μ learned). Sensitivity maps are fixed ESPIRiT maps (not learned). The mask passed to the network defines the data-consistency set: the full acquired set at inference, and the subset Θ for SSDU and zero-shot training. Suggested diagram: one figure of the unrolled block (could be drawn in TikZ; no PNG supplied).

### 6.4 Supervised ceiling
Same backbone trained on (undersampled input, fully sampled RSS target) pairs with loss `L1 + (1 − SSIM)` on magnitude images.
**Deviation from the proposal:** the proposal planned inference from a released E2E-VarNet checkpoint (Gate 1) with a trained fallback. We used the fallback, our own supervised model on the shared backbone, so the supervised–self-supervised gap is measured on an *identical* architecture. This is a "ceiling" for this 113k-parameter backbone, **not** for state-of-the-art VarNets, and the report should say so.

### 6.5 Dataset-level self-supervision: SSDU [5]
Per slice and per iteration, the acquired set Ω is randomly split: Λ = 40% of Ω (never the 5×5 k-space centre) and Θ = Ω \ Λ. The network sees only Θ, and the loss is the normalised L1+L2 k-space distance between `A x̂` and the measured `y` **on Λ only**. No reference image is ever used in training or in model selection (validation also uses a reference-free held-out k-space loss with fixed splits). Illustration: `fig_ssdu_split.png`.
**Deviation:** our own implementation, not the DeepInverse one from SSIBench named in the proposal.

### 6.6 Training setup
Adam, lr 3e-4, batch size 1 (matrix sizes differ between volumes), 30 epochs planned, one model per (mode, R) with the best-validation checkpoint kept. ≈4–5 min/epoch on an L40S GPU. 358 training / 94 validation slices.
**Honest caveat:** three of the four runs were killed by the cluster's low-GPU-utilisation policy shortly before the end (completed epochs: supervised R=4 28/30, SSDU R=4 29/30, SSDU R=8 27/30; supervised R=8 finished 30/30). The best-validation checkpoint was used. The curves had flattened, but the SSDU models are possibly slightly under-trained. `fig_training_curves.png` shows the curves (the supervised loss has transient spikes around epochs 15 and 24, which recover).

### 6.7 Zero-shot arm [6] (implemented, not evaluated)
`fit_zero_shot` trains a *fresh* backbone from scratch on one scan: acquired samples are split into a validation set Γ (20% of Ω) and K = 10 random (Θₖ, Λₖ) training pairs on the rest; early stopping uses the loss on Γ (patience 20, max 100 epochs, lr 1e-3). Per-scan fits at both R on the frozen test set, with timing, are the next step. **Do not claim any zero-shot results in the midterm.**

---

## 7. Results (in-distribution test set, v2 protocol)

**Protocol.** 6 test volumes (3 AXT2 + 3 AXT1POST), equispaced mask, edge slices skipped, mean ± SD across volumes. The CS λ comes from validation. A first protocol ("v1", which included edge slices and used only 4 validation volumes) was superseded and is **not** comparable; do not mix its numbers in (v1 CS gave 34.0 dB at R=4 because of the different slice range).

### Table 1: Main results (also `report/tables/results_test_id.md`)

| R | Method | NMSE ↓ | PSNR (dB) ↑ | SSIM ↑ | Recon time / vol (s) |
|---|---|---|---|---|---|
| 4 | Zero-filled | 0.058 ± 0.022 | 27.33 ± 1.47 | 0.495 ± 0.068 | 0.02 |
| 4 | CS (ℓ1-wavelet) | 0.032 ± 0.017 | 30.23 ± 2.46 | 0.605 ± 0.083 | 1.20 |
| 4 | SSDU | 0.025 ± 0.013 | 31.29 ± 1.87 | 0.612 ± 0.068 | 0.19 |
| 4 | Supervised | **0.012 ± 0.006** | **34.23 ± 2.06** | **0.887 ± 0.032** | 0.49 |
| 8 | Zero-filled | 0.122 ± 0.021 | 24.44 ± 0.81 | 0.414 ± 0.065 | 0.02 |
| 8 | CS (ℓ1-wavelet) | 0.051 ± 0.017 | 28.38 ± 1.62 | 0.567 ± 0.090 | 1.10 |
| 8 | SSDU | 0.041 ± 0.013 | 29.25 ± 1.07 | 0.536 ± 0.071 | 0.18 |
| 8 | Supervised | **0.028 ± 0.007** | **30.82 ± 1.25** | **0.845 ± 0.026** | 0.20 |

Figures: `fig_results_bars.png` (bars with per-volume dots), `fig_recon_R4.png` and `fig_recon_R8.png` (reconstruction, |error|, zoomed ROI; single AXT2 slice, so per-slice numbers differ from the volume means), `fig_psnr_vs_time.png`.

### What the results show (use these as the discussion points)
1. **Ordering by PSNR/NMSE is the expected ladder:** supervised > SSDU > CS > zero-filled at both R. All learned arms beat zero-filled by 4–7 dB.
2. **Self-supervision is competitive without references.** SSDU beats the tuned CS reference by +1.1 dB (R=4) and +0.9 dB (R=8) in PSNR, and it wins on **6 of 6 volumes at both R** (paired). Gains are modest relative to the SD across volumes (1–2.5 dB), so with n = 6 they are indicative, not statistically established.
3. **Cost of removing supervision:** the supervised model is **+2.9 dB (R=4) and +1.6 dB (R=8)** better than SSDU in PSNR, and better on 6 of 6 volumes (paired difference at R=4: mean 2.94, min 1.42, max 4.76 dB; at R=8: mean 1.58, min 0.60, max 2.68 dB). The gap *narrows* at R=8.
4. **SSIM tells a different story.** The supervised SSIM (0.89/0.85) is far above SSDU (0.61/0.54) and CS (0.61/0.57). SSDU's SSIM is about equal to CS at R=4 and *below* CS at R=8. **Caveat to state:** the supervised model is trained directly on an SSIM-based loss and the self-supervised model is not, which inflates the supervised SSIM advantage; compare PSNR/NMSE as the fairer metrics. This echoes the SSIBench observation that the ranking depends on the metric [13].
5. **Qualitatively** (`fig_recon_R*.png`), zero-filled shows strong aliasing ghosts; CS yields blocky/over-smoothed texture (Haar artefacts); SSDU is sharper than CS but retains residual noise-like errors; the supervised result has the lowest error everywhere. All methods struggle most near the posterior brain periphery, where coil sensitivity is low.
6. **Per-volume cost:** the network takes ≈0.2 s/volume versus ≈1.1–1.2 s for CS. The 0.49 s for supervised at R=4 is likely a one-off warm-up effect rather than a real difference (same architecture and identical inference path as the other three models). Say that timings are indicative (single run, shared cluster node).
7. **Consistency across contrasts** (mean PSNR dB, 3 volumes per cell): at R=4, AXT1POST: ZF 28.4 / CS 30.6 / SSDU 32.0 / Sup 34.7; AXT2: ZF 26.3 / CS 29.9 / SSDU 30.6 / Sup 33.7. At R=8, AXT1POST: 24.8 / 29.6 / 29.9 / 31.6; AXT2: 24.1 / 27.2 / 28.6 / 30.1. The ordering holds in every cell.

**Limitations to state honestly:** small subset (30 training volumes, 6 test volumes; one seed); a small backbone (113k parameters) trained for 30 epochs; three of four runs stopped at epochs 26–28; only equispaced masks tested so far; our supervised arm is not the published VarNet.

---

## 8. Remaining work and timeline

(The proposal listed the midterm for Nov 7; the submitted deadline for this report is Nov 18, so the schedule below is compressed relative to the proposal. Say so briefly, and give the updated plan.)

| # | Task | Approach / deliverable | Owner | Target date |
|---|---|---|---|---|
| 6.2 | Mentor meeting 3 | Present the midterm ladder and the zero-shot implementation; sanity-check the early-stopping criterion | Z. Bak | Nov 18–20 |
| 6.3 | Zero-shot per-scan fits | Run `fit_zero_shot` on the 6 in-distribution test volumes at R=4 and R=8 (12 fits), logging wall-clock time per scan; compare accuracy vs. time with the trained arms | Z. Bak | Nov 28 |
| 4.2 | Multi-mask SSDU (optional) | `train.py --mode ssdu --R 8 --n_masks 4` (~2 h GPU) and a Θ/Λ-ratio ablation, only if time allows | Z. Bak | Dec 2 (optional) |
| 7.1 | Held-out contrast | Evaluate all four rungs on the 6 AXFLAIR volumes, never seen in training | Z. Bak | Dec 2 |
| 7.2 | Unseen mask | Evaluate on random-line and Gaussian masks never used in training (masks already implemented) | Z. Bak | Dec 5 |
| 7.3 | Analysis | Accuracy vs. per-scan time across all conditions; identify where the ladder inverts | Z. Bak | Dec 7 |
| 8.1 | Results and figures | Full results matrix; scripts regenerate every table and figure (`scripts/make_report_assets.py` already does this for the midterm) | Z. Bak | Dec 10 |
| 8.2 | Mentor meeting 4 | Dry run of the talk; flag claims not supported by results | Z. Bak | Dec 11 |
| 9 | Presentation (~10 min) | Slides + demo | Z. Bak | Dec 16 |
| 10 | Final report and repository | Add summary and repository section; upload code, configs, weights | Z. Bak | Dec 19 |

**Risks:** (i) HPC GPU queue and the low-utilisation kill policy (mitigation: only L40S works reliably; checkpoint every epoch; keep jobs short); (ii) zero-shot fits cost minutes per scan, so 12–24 fits need a budget (reduce max epochs, or fit on a subset of slices); (iii) per **Gate 2** in the proposal, if the zero-shot arm slips, narrow the shift experiment to one trained-versus-scan-specific pair.

---

## 9. References (IEEE style; [1]–[13] from the proposal, [14]–[16] added)

[1] K. Hammernik, T. Küstner, B. Yaman, Z. Huang, D. Rueckert, F. Knoll, and M. Akçakaya, "Physics-driven deep learning for computational magnetic resonance imaging: Combining physics and machine learning for improved medical imaging," *IEEE Signal Process. Mag.*, vol. 40, no. 1, pp. 98–114, Jan. 2023.

[2] J. Zbontar *et al.*, "fastMRI: An open dataset and benchmarks for accelerated MRI," arXiv:1811.08839, 2018. [Online]. Available: https://fastmri.med.nyu.edu/

[3] K. Hammernik, T. Klatzer, E. Kobler, M. P. Recht, D. K. Sodickson, T. Pock, and F. Knoll, "Learning a variational network for reconstruction of accelerated MRI data," *Magn. Reson. Med.*, vol. 79, no. 6, pp. 3055–3071, Jun. 2018.

[4] A. Sriram, J. Zbontar, T. Murrell, A. Defazio, C. L. Zitnick, N. Yakubova, F. Knoll, and P. Johnson, "End-to-end variational networks for accelerated MRI reconstruction," in *Proc. MICCAI*, Cham, Switzerland: Springer, 2020, pp. 64–73.

[5] B. Yaman, S. A. H. Hosseini, S. Moeller, J. Ellermann, K. Uğurbil, and M. Akçakaya, "Self-supervised learning of physics-guided reconstruction neural networks without fully sampled reference data," *Magn. Reson. Med.*, vol. 84, no. 6, pp. 3172–3191, Dec. 2020.

[6] B. Yaman, S. A. H. Hosseini, and M. Akçakaya, "Zero-shot self-supervised learning for MRI reconstruction," arXiv:2102.07737, 2021.

[7] B. Yaman, S. A. H. Hosseini, S. Moeller, J. Ellermann, K. Uğurbil, and M. Akçakaya, "Multi-mask self-supervised learning for physics-guided neural networks in highly accelerated MRI," arXiv:2008.06029, 2020.

[8] H. Pei, N. Janjušević, R. Luo, D. Xia, X. Xu, W. Moore, Y. Wang, H. Chandarana, and L. Feng, "Hybrid learning: A combination of self-supervised and supervised learning for joint MRI reconstruction and denoising in low-field MRI," *Phys. Med. Biol.*, vol. 71, no. 12, Art. no. 125029, Jun. 2026, doi: 10.1088/1361-6560/ae792b.

[9] N. Janjušević, A. Khalilian-Gourtani, A. Flinker, L. Feng, and Y. Wang, "GroupCDL: Interpretable denoising and compressed sensing MRI via learned group-sparsity and circulant attention," *IEEE Trans. Comput. Imag.*, vol. 11, pp. 201–212, 2025, doi: 10.1109/TCI.2025.3539021.

[10] N. Janjušević, A. Khalilian-Gourtani, Y. Wang, and L. Feng, "Learned primal-dual splitting for self-supervised noise-adaptive MRI reconstruction," in *Proc. IEEE 22nd Int. Symp. Biomed. Imag. (ISBI)*, Apr. 2025, pp. 1–4, doi: 10.1109/ISBI60581.2025.10980799.

[11] M. Uecker *et al.*, "ESPIRiT—An eigenvalue approach to autocalibrating parallel MRI: Where SENSE meets GRAPPA," *Magn. Reson. Med.*, vol. 71, no. 3, pp. 990–1001, Mar. 2014.

[12] M. Lustig, D. Donoho, and J. M. Pauly, "Sparse MRI: The application of compressed sensing for rapid MR imaging," *Magn. Reson. Med.*, vol. 58, no. 6, pp. 1182–1195, Dec. 2007.

[13] A. Wang, S. McDonagh, and M. Davies, "Benchmarking self-supervised learning methods for accelerated MRI reconstruction," *J. Mach. Learn. Biomed. Imag. (MELBA)*, 2026; arXiv:2502.14009.

*Added for the midterm (verify the details before submission):*

[14] A. Beck and M. Teboulle, "A fast iterative shrinkage-thresholding algorithm for linear inverse problems," *SIAM J. Imag. Sci.*, vol. 2, no. 1, pp. 183–202, 2009.

[15] H. K. Aggarwal, M. P. Mani, and M. Jacob, "MoDL: Model-based deep learning architecture for inverse problems," *IEEE Trans. Med. Imag.*, vol. 38, no. 2, pp. 394–405, Feb. 2019.

[16] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," *IEEE Trans. Image Process.*, vol. 13, no. 4, pp. 600–612, Apr. 2004.

Statement on AI use (the proposal had one; keep it brief in the report if the course requires it): LLM assistance was used for code development support, figure scripting, and polishing of the text.

---

## 10. Figures and tables: captions, placement, page budget

All paths are relative to `report/figs/` (PNG, 150 dpi). In IEEEtran use `figure*` for double-column width and `figure` for single-column width.

| File | Width | Section | Suggested caption |
|---|---|---|---|
| `fig_dataset_splits.png` | col | §5.1 | Fig. 1. Dataset subset: (a) number of volumes per split and contrast; AXFLAIR is held out for the distribution-shift test only; (b) physical receive-coil counts (all compressed to 8 virtual coils). |
| `fig_contrasts.png` | col (optional) | §5.1 | Fig. 2. Example fully sampled slices of the three contrasts (RSS images); AXFLAIR (red) is never seen in training. |
| `fig_kspace_masks.png` | col or full | §5.2 | Fig. 3. Retrospective undersampling: fully sampled k-space, equispaced masks at R=4 and R=8 (ACS band kept), a random-line mask used as the unseen mask, the zero-filled images that show the aliasing, and the R=8 sampling profile. |
| `fig_espirit_maps.png` | full (optional) | §5.2 | Fig. 4. ESPIRiT sensitivity maps (magnitude and phase) for the 8 virtual coils of one slice. |
| `fig_ssdu_split.png` | col | §6.5 | Fig. 5. SSDU splitting of acquired lines Ω into Θ (data consistency, 60%) and Λ (loss, 40%). |
| `fig_training_curves.png` | col | §6.6 | Fig. 6. Training and validation loss for (a) the supervised model and (b) SSDU at R=4 (solid) and R=8 (dashed). |
| `fig_cs_sweep.png` | col | §6.2 | Fig. 7. Validation PSNR and SSIM of CS as a function of λ (8 volumes); best λ is 1e-3 at R=4 and 3e-3 at R=8. |
| `fig_results_bars.png` | full | §7 | Fig. 8. PSNR, SSIM, NMSE on the 6 in-distribution test volumes (bars: mean ± SD; dots: individual volumes). |
| `fig_recon_R4.png` | full | §7 | Fig. 9. Reconstructions, |error| maps and zoomed ROI at R=4 for one AXT2 test slice. |
| `fig_recon_R8.png` | full | §7 | Fig. 10. Same at R=8. |
| `fig_psnr_vs_time.png` | col (optional) | §7 | Fig. 11. Accuracy vs. per-volume reconstruction time (log scale); to be extended with the zero-shot arm. |

**Tables:** Table I (method ladder, from §3), Table II (splits, from §5.1), Table III (main results, §7). Also optional: CS sweep (§6.2).

**Page budget (5 pages max):** abstract+intro+overview 0.6 p; literature 0.3 p; data/pipeline 0.8 p (Fig. 1, 3); methods 1.0 p (Fig. 5, 7, 6); results 1.3 p (Table III, Fig. 8, 9 — Fig. 10 only if space); remaining work 0.5 p; references 0.5 p. Drop Figs. 2, 4, 11 first if over budget. The pages are tight, so Fig. 9 and Fig. 10 could be merged into one figure with only the zoomed-ROI row.

**Reproducibility:** `python scripts/make_report_assets.py` (run via `scripts/common.sh` for paths) regenerates every figure and table from `runs/` and `results/v2/`. For the final report, the repository link (GitHub) will go in a new section; no link exists yet, so leave a placeholder in the midterm or omit.
