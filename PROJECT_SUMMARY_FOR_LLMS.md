# MR Image Reconstruction Project: Full Summary (for LLMs helping with the presentation, final report and Q&A)

Written 2026-12-16 from the code, result CSVs, `PROGRESS.md`, `presentation/TALK_SCRIPT.md` and the midterm report source. Where a number comes from a file, the file is named. Anything not run is marked **NOT DONE**. Do not invent results beyond what is here.

- **Title:** Zero-Shot and Self-Supervised Physics-Driven Deep Learning for Accelerated MR Image Reconstruction
- **Talk title:** "Faster MRI Without Reference Images: How Much Supervision Do We Really Need?"
- **Author:** Zuzanna Bak (single-person team), ECE-GY 6123 Image and Video Processing, NYU Tandon, Fall 2026. Instructor Dr. Amir Khalilian-Gourtani; mentor Haoyang Pei (NYU Grossman, Center for Biomedical Imaging).
- **Deadlines:** presentation 2026-12-16 (about 6.5 min plus about 3 min Q&A); final report 2026-12-19. Midterm report was submitted 2026-11-18.
- **Project folder:** `/home/zab2006/MR Image Reconstruction/`

---

## 1. One-paragraph summary

Accelerated MRI measures only a fraction of k-space (frequency-domain lines), so the zero-filled image is aliased and must be reconstructed. Deep-learning reconstructions are most accurate when trained with fully sampled reference images, but such references are often unavailable. This project asks a controlled question: **if the network architecture is held fixed and only the training supervision changes, how much accuracy is lost as supervision is removed, and does the ordering survive distribution shift?** One shared unrolled (MoDL-style) network is trained three ways: supervised (true image), SSDU self-supervised (held-out k-space, no reference images), and zero-shot (a fresh network fitted to a single scan). Classical compressed sensing (CS-SENSE) and zero-filled are the floor. Evaluation uses fastMRI brain multicoil data at 4x and 8x acceleration, on the training contrast, on a held-out contrast (AXFLAIR), and on unseen sampling masks (random, Gaussian).

**Headline findings** (6 held-out test volumes, single seed, 113k-parameter backbone):
1. Supervised is best everywhere. Zero-shot is the best reference-free method in all 8 conditions.
2. Removing supervision costs about 1.5-2.7 dB at R=4 but only about 0.1-0.9 dB at R=8 (zero-shot vs supervised).
3. SSDU beats CS in-distribution, but not clearly under contrast shift at R=8 (27.84 vs 28.00 dB).
4. Zero-shot needs no dataset but costs about 70 s/volume (plus about 11-17 s prep), against about 0.19 s for a trained network and about 1.06 s for CS.
5. Contrast shift (AXFLAIR) costs every learned method about 1.4-3.0 dB; it does not erode the supervised lead.
6. A larger backbone, a longer schedule and more seeds each change results by only about 0.2-0.5 dB, which is comparable to seed variance.

---

## 2. Motivation and background

- MRI has excellent soft-tissue contrast and no ionizing radiation, but it is slow. Motion artifacts and scanner time cost are the reasons to accelerate.
- The scanner measures **k-space** (spatial frequencies), not pixels. The image is the inverse Fourier transform. Acceleration factor R means keeping about 1/R of the phase-encode lines (R=4: 25%, R=8: 12.5%).
- Skipping lines causes **aliasing** (ghost copies folded on the brain). With fewer measurements than unknowns the problem is ill-posed, so a prior is needed. Multiple receive coils (parallel imaging) give different views and help.
- **Forward model:** y_c = M F S_c x + noise, where S_c is the sensitivity map of coil c, F the 2D Fourier transform, M the undersampling mask. The reconstruction recovers x from y.
- **Four method families (the "ladder" of decreasing supervision):**
  1. Compressed sensing (Lustig 2007): hand-made sparsity prior (wavelet), no training data, slow, blocky.
  2. Supervised deep learning (2018 onward; VarNet, MoDL, etc.): learns the prior from fully sampled references. Most accurate but needs references.
  3. Self-supervised SSDU (Yaman 2020): trains on undersampled data only by hiding part of the measured samples and predicting them.
  4. Zero-shot ZS-SSL (Yaman 2021): trains a fresh network from scratch on one scan's own samples.
- **Gap addressed:** these are usually evaluated in different papers with different networks. The SSIBench benchmark excludes per-scan methods by design. This project puts all rungs on one backbone and one evaluation protocol.

---

## 3. Data

- **fastMRI brain multicoil** (train batch 0, 99 GB tar.xz at `/scratch/zab2006/fastmri_brain/`). A 50-volume subset was extracted (22 AXT2, 22 AXT1POST, 6 AXFLAIR; 20 GB).
- **Splits** (`splits.json`): train 30 volumes, val 8, test_id 6 (all from AXT2/AXT1POST), test_shift 6 (all **AXFLAIR**, a contrast never seen in training or validation; test only).
- Training used 358 train / 94 val slices (edge slices skipped: `skip_edges=2` per end).
- **Preprocessing per slice** (`mrrecon/data.py`, `espirit.py`, `masks.py`):
  - Crop readout to 320 (done in the hybrid domain).
  - Retrospective undersampling with a Cartesian mask along phase-encode.
  - SVD coil compression to **8 virtual coils**.
  - **ESPIRiT** sensitivity maps estimated from the autocalibration region (32 calibration lines); maps are fixed (not learned).
  - Target = root-sum-of-squares (RSS) of the fully sampled data, centre-cropped to 320x320.
- **Masks** (`mrrecon/masks.py`): fastMRI convention with a fully sampled centre (ACS) band, 8% at R=4 and 4% at R=8.
  - *equispaced*: every R-th line with random offset (used for training and the in-distribution test).
  - *random*: Bernoulli random lines (unseen at test time).
  - *gaussian*: variable-density Gaussian lines (unseen at test time).
- **Extra data (partially used):** 30 extra AXT2 and 30 extra AXT1POST volumes were extracted to `raw_extra` (`splits_extra.json`) for a data-scaling sweep. Batch 1 (another 99 GB) was downloaded but not extracted. Test and val sets are unchanged. No AXFLAIR was ever used for training.

---

## 4. Methods

### 4.1 Shared backbone: unrolled network (`mrrecon/unrolled.py`)
MoDL-style: x_{t+1} = argmin_x ||A x - y||^2 + mu ||x - D_theta(x_t)||^2, solved by conjugate gradient (CG).
- **Base config:** 8 unrolls, **one CNN shared across unrolls** (5-layer residual CNN, 64 channels, real/imag as 2 channels; **113k parameters**), 6 CG iterations, learned scalar mu (init 0.05), fixed ESPIRiT maps.
- The data-consistency step always uses the acquired mask, so the output respects the measured k-space. In SSDU and zero-shot training, DC uses only the visible subset Theta.
- **Scaled config ("L"):** 10 unrolls, 128 channels.

### 4.2 Baselines (`mrrecon/baselines.py`)
- **Zero-filled (ZF):** inverse FFT of the undersampled k-space, coil-combined.
- **CS-SENSE:** min 0.5||Ax-y||^2 + lambda ||Psi x||_1 with Psi an orthonormal Haar wavelet (3 levels, cycle-spinning shift to reduce blocking), 100 iterations. Lambda was tuned on 8 val volumes: 1e-3 at R=4, 3e-3 at R=8 (grid 1e-4..3e-2).

### 4.3 Supervised (`train.py --mode supervised`)
Loss = L1 + (1 - SSIM) on magnitude images against the fully sampled RSS target. Adam, lr 3e-4, 30 epochs, batch of 1 slice. Model selection by supervised validation loss. Separate model per R.

### 4.4 SSDU (`mrrecon/selfsup.py`, `train.py --mode ssdu`)
- Split the acquired set Omega into Theta (input, 60%) and Lambda (held-out loss set, rho = 0.4, never the 5x5 k-space centre). A **new random split is drawn every iteration**.
- The network sees only y*Theta; the loss is a normalised L1+L2 on the held-out measured samples Lambda only: ||A x_hat - y||_Lambda. **No reference image is ever used.**
- Model selection uses a reference-free validation loss (k-space loss on held-out samples with fixed seeds).
- **Multi-mask SSDU (mm4):** 4 splits per slice per step. Trained only 20 epochs.
- This is our own implementation, not the DeepInverse/SSIBench one.

### 4.5 Zero-shot (ZS-SSL, `fit_zero_shot`)
- For ONE test volume: acquired points are split 3 ways. A validation set Gamma (20% of Omega) and K=10 random (Theta_k, Lambda_k) training pairs from the rest (rho 0.4).
- A **fresh network is trained from scratch** on that volume's own samples (Adam lr 1e-3, max 100 epochs, early stopping on the Gamma loss with patience 20, best-validation weights restored). One fit per volume (all slices of the volume are trained together), not one fit per slice.
- Truth is used only to report dB, never for training or stopping.

### 4.6 Evaluation (`evaluate.py`)
- Volume-level NMSE, PSNR, SSIM (fastMRI-style, per volume), wall-clock seconds, prep seconds. 6 volumes per test set, R in {4, 8}.
- Clean timing protocol (job 26501743): one process on one GPU, warm-up pass, CUDA synchronization.

---

## 5. Results (all numbers: mean over 6 test volumes, PSNR dB / SSIM unless stated)

### 5.1 Main matrix (`report/tables/robustness_psnr_ssim.md`, `results/v3/*.csv`)
PSNR (dB):

| Condition | R | ZF | CS | SSDU | SSDU-mm4 | Supervised | Zero-shot |
|---|---|---|---|---|---|---|---|
| In-distribution (equispaced) | 4 | 27.33 | 30.23 | 31.29 | 31.13 | **34.23** | 32.00 |
| In-distribution | 8 | 24.44 | 28.38 | 29.25 | 29.58 | **30.82** | 30.72 |
| AXFLAIR (new contrast) | 4 | 27.24 | 28.65 | 28.93 | 28.87 | **31.20** | 29.51 |
| AXFLAIR | 8 | 25.99 | 28.00 | 27.84 | 27.96 | **29.42** | 28.53 |
| Random mask | 4 | 27.27 | 29.98 | 31.14 | 31.01 | **33.47** | 31.93 |
| Random mask | 8 | 24.61 | 28.07 | 28.79 | 29.04 | **30.00** | 29.84 |
| Gaussian mask | 4 | 28.43 | 31.19 | 31.72 | 31.54 | **35.37** | 32.72 |
| Gaussian mask | 8 | 24.89 | 29.41 | 30.21 | 30.51 | **32.08** | 31.62 |

In-distribution SSIM: R4: ZF 0.495, CS 0.605, SSDU 0.612, Supervised 0.887. R8: ZF 0.414, CS 0.567, SSDU 0.536, Supervised 0.845. In-dist NMSE at R4/R8: ZF 0.058/0.122, CS 0.032/0.051, SSDU 0.025/0.041, Supervised 0.012/0.028. Zero-shot SSIM is about 0.58-0.73. Other conditions are in `results/v3/`.

AXFLAIR SSIM (R4 / R8): ZF .446/.375, CS .505/.487, SSDU .528/.455, Supervised .760/.716.

**Supervised minus zero-shot (dB):** R4: 2.2 (in-dist), 1.7 (AXFLAIR), 1.5 (random), 2.7 (gaussian). R8: 0.10 (in-dist), 0.89 (AXFLAIR), 0.16 (random), 0.46 (gaussian). So "removing supervision costs about 1.5-2.7 dB at 4x but under 1 dB at 8x".

### 5.2 Cost of the new contrast
AXFLAIR costs supervised 3.0 dB (R4) and 1.4 dB (R8); zero-shot 2.5 and 2.2 dB. So zero-shot degrades slightly more at R8. There is **no sign that shift erodes the supervised advantage** here. (The original midterm hypothesis, "at what shift does the supervised advantage disappear", was therefore not supported. The framing was changed to "what does reference-free reconstruction cost, and what does per-scan fitting buy over dataset SSL".)

### 5.3 Timing (clean, in-distribution only, `results/v3/timing/id_R{4,8}.csv`)
Mean reconstruction seconds per volume: ZF 0.011; CS 1.06; supervised 0.188; SSDU 0.183; SSDU-mm4 0.183; **zero-shot about 70 s** (R4 71.9, R8 69.5) plus about 11-17 s ESPIRiT prep. Zero-shot is about 370x slower than a trained network and about 65x slower than CS.
- Earlier numbers that should NOT be quoted: supervised R4 "0.49 s" (warm-up artifact) and zero-shot "about 250 s" (came from 6 parallel shards sharing one GPU).
- Timing exists only for the in-distribution condition. Timing of scaled models was not measured.

### 5.4 Capacity, schedule and seed checks (`results/v3/scaledL_*.csv`, `night_*.csv`)
Base-backbone single-seed results are in 5.1. Extra runs, in-dist PSNR (R4 / R8):

| Model | Supervised | SSDU |
|---|---|---|
| Base, seed 0 (table above) | 34.23 / 30.82 | 31.29 / 29.25 |
| Base, seed 1 | 34.01 / 30.61 | 31.18 / 29.33 |
| Base, seed 2 | 34.11 / 31.17 | 31.63 / 29.28 |
| Scaled (10 unrolls, 128 ch), 15 epochs | 34.51 / 30.23 | 31.79 / 29.57 |
| Scaled, 30 epochs ("L30") | 34.45 / 30.72 | 31.83 / 29.32 |

AXFLAIR (R4 / R8) for the seeds and L30: Supervised s1 31.26/29.62, s2 31.26/29.29, L30 31.33/29.51; SSDU s1 28.89/27.85, s2 29.20/27.70, L30 29.35/27.99.

Readings:
- **Seed spread** is about 0.2 dB (R4) and up to about 0.55 dB (supervised R8, 30.61-31.17). This is the same size as most differences between SSDU variants, so **do not over-claim** SSDU vs mm4 vs scaled.
- Scaling the backbone gives at most about +0.2 to +0.5 dB at R4 and nothing at R8. Scaled supervised R4 (34.5 dB) is still below published fastMRI numbers, so capacity does not explain the gap to the literature (likely also fewer volumes, the 8-virtual-coil compression, our own preprocessing and the short schedule).
- Zero-shot at R8 in-dist (30.7) is on par with or above the scaled supervised model at 15 epochs (30.2), but the 30-epoch scaled run (30.72) and seed runs (30.6-31.2) remove that conclusion; say "comparable", not "better".

### 5.5 Qualitative
Single-slice example at R8 (talk slide 9): ZF full of aliasing, CS smoother but blocky, SSDU sharper, zero-shot about 27.7 dB vs CS 27.3 on that slice, supervised 29.8 dB. Hardest region for all methods: back of the head (weakest coil sensitivity). Figures are in `presentation/out/` and `report/figs/`.

---

## 6. Interpretation (what to say)

- Supervised > zero-shot > SSDU > CS > ZF in PSNR in the in-distribution condition, at both R.
- **The supervision gap shrinks with acceleration.** At R=8 the problem is harder for everyone, and the per-scan prior from zero-shot almost matches a dataset-trained supervised network. At R=4 supervised is clearly ahead.
- Zero-shot's advantage over SSDU is bought with per-scan compute and not with data. SSDU amortizes training across a dataset and then reconstructs in 0.2 s.
- SSDU in-distribution beats CS on 6/6 volumes at both R (PSNR). That claim is **in-distribution only**: under AXFLAIR at R8 SSDU (27.84) is slightly below CS (28.00), and at R4 the margin is only 0.3 dB.
- Supervised is best under every shift tested, perhaps because the 6-volume test set and a small shift (same scanner, different contrast) do not break it. The data cannot tell whether a larger shift would.

---

## 7. Deviations, limitations and caveats (state these honestly)

1. **n = 6 test volumes per condition, mostly one training seed, no confidence intervals or paired tests.** Gaps below about 0.5 dB are within noise. Paired per-volume statistics were planned but **NOT DONE** (the per-volume CSVs exist for them).
2. The supervised ceiling is **our own supervised model on the shared backbone**, not the released E2E-VarNet. SSDU is our own implementation, not the SSIBench/DeepInverse one.
3. **Small network (113k parameters) and small data (30 training volumes, 358 slices).** Absolute dB is below published fastMRI numbers.
4. **SSIM comparison is biased:** the supervised model is trained directly with an SSIM loss, which inflates its SSIM gap (about 0.89 vs 0.61 at R4). Prefer PSNR/NMSE for cross-method claims. Zero-shot SSIM is also not directly comparable.
5. Three of the four original base models were stopped at epochs 26-28 of 30 by the HPC low-GPU-use policy (best.pt used); SSDU was slightly under-trained. Multi-mask SSDU trained only 20 epochs. The original runs cannot be resumed (last.pt deleted); seeds 1/2 are full 30-epoch replacements.
6. **Zero-shot early-stops on a held-out part of the same scan** (no reference), fits per volume, not per slice. Timing includes the fit but not ESPIRiT prep (reported separately).
7. Timing was measured in-distribution only, on one GPU type; zero-shot accuracy was re-fit once for timing and moved by up to 0.2 dB (32.00 -> 32.03 at R4; 30.72 -> 30.53 at R8), which is another indication of the noise floor.
8. ESPIRiT maps are fixed, not learned, and are computed from the undersampled calibration region. Retrospective undersampling of fully sampled data (not prospective acceleration).
9. Midterm claims that no longer hold: "zero-shot not evaluated", "shift experiments not started", and "SSDU beats CS on every volume" (in-dist only).

---

## 8. Status of planned work (relative to the midterm plan)

| Item | Status |
|---|---|
| Pipeline: data, ESPIRiT, masks, metrics, tests (17 unit tests plus an end-to-end test) | DONE |
| Baselines: ZF, CS with lambda tuning | DONE |
| Supervised, SSDU, multi-mask SSDU | DONE |
| Zero-shot per-scan fits | DONE, all 8 conditions |
| Held-out contrast (AXFLAIR) | DONE, all methods |
| Unseen masks (random, Gaussian) | DONE, all methods |
| Clean timing (warm-up, CUDA sync) | DONE, in-dist only |
| Scaled backbone (10 unrolls, 128 ch; 15 and 30 epochs) | DONE |
| Seeds 1 and 2 of the base models | DONE |
| Data-scaling sweep (10, 20 training volumes; supervised and SSDU; R4/R8) | Models trained (`runs/*_n10_*`, `runs/*_n20_*`); **evaluation NOT DONE**, no result CSV exists. The N=60/90 runs were **NOT DONE**. |
| Paired per-volume statistics | NOT DONE |
| Accuracy-vs-time figure over all conditions | Only an in-dist version exists (`presentation/out/f14_accuracy_vs_time.png`) |
| Reconstruction figures with zero-shot and an AXFLAIR example | Done for the talk (`presentation/out/f8_recon_*`); report figures still partly v2 |
| Mentor-agreed scaled architecture | No record in the folder |

---

## 9. Code and file map

- `mrrecon/`: `data.py`, `espirit.py`, `masks.py`, `ops.py` (FFT/SENSE operators), `metrics.py`, `baselines.py`, `haar.py`, `unrolled.py`, `losses.py`, `selfsup.py`.
- `train.py` (modes supervised and ssdu, `--n_masks`, `--unrolls`, `--ch`, `--seed`, `--n_train_vols`, `--extra`), `evaluate.py` (methods `zf`, `cs`, `ckpt:<path>`, `zs`).
- `scripts/`: Slurm and driver scripts for each experiment (`exp_*.sbatch`, `shard_eval.sh`, `make_final_assets.py`, `make_report_assets.py`).
- `runs/`: checkpoints and logs (`supervised_R*`, `ssdu_R*`, `ssdu_mm4_R*`, `*L_R*`, `*L30_R*`, `*_s1_*`, `*_s2_*`, `*_n10_*`, `*_n20_*`).
- `results/`: `v2/` (first protocol, edge slices skipped), `v3/` (final matrix, timing, scaled, seeds).
- `report/`: `MIDTERM_REPORT_SOURCE.md`, `figs/`, `tables/`. `presentation/`: `deck.html`, `deck_dark.html`, `TALK_SCRIPT.md`, figures and GIFs.
- `PROGRESS.md`: detailed running log (has the full job history).
- **Environment:** Python venv `/scratch/zab2006/dl_p2_venv` (torch 2.7.1, py3.13) plus `/scratch/zab2006/mrrecon_pylib313`; Slurm account `torch_pr_60_general`, GPU partition `l40s_public`. `scripts/common.sh` sets both.

---

## 10. Likely Q&A (short answers grounded in the data)

**Why a single shared backbone?** To isolate the effect of supervision; published comparisons change the network and the training together.

**Why is zero-shot better at R=8 than R=4 relative to supervised?** At R=8 the supervised model also has less information to work with and the dataset prior is less able to fix it, so the gap narrows to 0.1-0.9 dB; at R=4 supervised uses dataset knowledge well (2-2.7 dB lead). We only observe this; we did not run an experiment isolating the cause.

**Why is SSIM so much higher for supervised?** It is trained with an SSIM loss. Use PSNR for cross-method claims.

**Is zero-shot practical?** About 70 s per volume plus prep on a GPU: not for routine scanning, but it needs no dataset. It is useful where no training data exists.

**Does SSDU really beat compressed sensing?** In-distribution yes (+1.0 dB at R4, +0.9 dB at R8; 6/6 volumes). Under contrast shift at R8, no (27.84 vs 28.00).

**Did the new contrast break supervised?** It cost 1.4-3.0 dB but supervised stayed best in all conditions. The shift tested (T1/T2 to FLAIR, same scanner family) is moderate.

**Why are your dB lower than published fastMRI numbers?** A 113k-parameter model, 30 training volumes, 8 virtual coils, our own preprocessing, a short schedule. A 10-unroll, 128-channel model changes this by at most 0.5 dB, so capacity alone is not the reason.

**How reliable are the numbers?** Six test volumes; seed spread about 0.2-0.5 dB. Differences below that, for example SSDU vs mm4, are not meaningful. No confidence intervals were computed.

**Why Cartesian equispaced masks and not random?** The fastMRI brain convention; random and Gaussian were used as unseen-mask tests.

**Why fixed ESPIRiT maps?** Standard for MoDL and zero-shot; it keeps the backbone shared and removes a confounder. An end-to-end learned sensitivity estimate (as in E2E-VarNet) was not tried.

**What would you do next?** More volumes and more seeds with paired statistics; the data-scaling sweep evaluation (models already trained); a stronger shift (different scanner or field strength); timing under shift; comparison to the published E2E-VarNet checkpoint.

**Was anything ever tuned on the test set?** No. CS lambda was tuned on the 8 validation volumes. The AXFLAIR volumes were never used in training or validation.
