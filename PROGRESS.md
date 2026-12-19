# PROGRESS — MR Image Reconstruction (read this first in a new session)

Project: "Zero-Shot and Self-Supervised Physics-Driven Deep Learning for Accelerated MR Image Reconstruction"
(ECE-GY 6123, Zuzanna Bak). Proposal: `BakZuzanna_project_proposal (2).pdf` (timeline = Table II).
Update the **Status**, **Jobs**, **Results** and **Log** sections whenever something changes.

**Current goal (set 2026-11-15):** have everything for the **midterm report (tasks 2–4)** ready by **Wed 2026-11-18**.
Zero-shot (task 6) and the distribution-shift experiments (task 7) come after the midterm.

## Environment / how to run
- Work dir: `/home/zab2006/MR Image Reconstruction` (path has spaces: always quote it; never use it in `#SBATCH --output`).
- Python: `/scratch/zab2006/dl_hw2_venv/bin/python` (torch 2.14, h5py). Default `python` has NO torch.
- Extra libs (scikit-image, pytest) live in `/scratch/zab2006/mrrecon_pylib`; `scripts/common.sh` sets `PY` and `PYTHONPATH`.
- Slurm: account `torch_pr_60_general`. GPU partition that works: `l40s_public` (`--gres=gpu:1`). Other GPU partitions rejected the allocation; `h200_public` queue was months out.
- Slurm logs: `/scratch/zab2006/mrrecon_logs/`.
- Tests: `PYTHONPATH=/scratch/zab2006/mrrecon_pylib $PY -m pytest tests/` (test_pipeline 17 pass; test_e2e passes, ~2.5 min).

## Data
- fastMRI brain multicoil train batch 0 downloaded: `/scratch/zab2006/fastmri_brain/brain_multicoil_train_batch_0.tar.xz` (99 GB, curl finished OK; xz integrity not separately verified, but extraction streamed fine).
- Extracted subset (`scripts/extract_subset.py`, job 23289176): `/scratch/zab2006/fastmri_brain/raw` — 50 volumes (22 AXT2, 22 AXT1POST, 6 AXFLAIR), 20 GB.
- Splits: `/scratch/zab2006/fastmri_brain/splits.json` = train 30 / val 8 / test_id 6 / test_shift 6 (all AXFLAIR = held-out contrast, test only).
- Training uses 358 train / 94 val slices.

## Code map (→ proposal task)
- `mrrecon/data.py`, `espirit.py`, `masks.py`, `metrics.py`, `ops.py` → 2.2 pipeline (ESPIRiT maps, 8 virtual coils, crop 320, equispaced/random/gaussian masks, NMSE/PSNR/SSIM).
- `mrrecon/baselines.py` → 3.1 floor (zero-filled, l1-wavelet CS-SENSE).
- `mrrecon/unrolled.py` → shared backbone: MoDL-style, 8 unrolls, shared 5-layer residual CNN (64 ch, 113k params), 6 CG iters, learned mu, fixed ESPIRiT maps.
- `train.py --mode supervised|ssdu --R 4|8 [--n_masks N]` → 3.2 / 4.1 / 4.2. 30 epochs default, Adam 3e-4, SSIM loss (supervised) or SSDU k-space loss (rho 0.4).
- `mrrecon/selfsup.py` (`ssdu_loss`, `fit_zero_shot`) → 4.1 / 6.1.
- `evaluate.py --methods zf cs ckpt:<path> zs ... --R ... --split val|test_id|test_shift --mask equispaced|random|gaussian --out csv` → 2.2 / 7.x.
- `scripts/`: `download.sbatch`, `extract.sbatch`, `train.sbatch` (array of 4), `cs_sweep.sbatch`, `eval.sbatch`.

## Deviations from the proposal (mention in report)
- Supervised ceiling is our own supervised model on the shared backbone (Gate 1 fallback), NOT the released E2E-VarNet checkpoint.
- SSDU is our own implementation, not the DeepInverse one from SSIBench.

## Jobs (as of 2026-11-16 20:10 EST)
| Job | What | State |
|---|---|---|
| 23291066 (array 0-3) | train: supervised R4/R8, ssdu R4/R8 (`runs/<mode>_R<R>/`) | DONE-ish: tasks 0,2,3 cancelled by low-GPU-use policy at epochs 26-28/30; task 1 (sup R8) finished. best.pt + log.json exist for all 4 |
| 23291068 | CS lambda sweep v1 on val (4 vols) | DONE -> `results/cs_val_R*_lam*.csv` (superseded by v2) |
| 23308882 | v1 CPU eval on test_id -> `results/mid_R4.csv`, `mid_R8.csv` | DONE (superseded by v2; edge slices included) |
| 23385948 | v2 CS sweep: 8 val vols, skip_edges=2, lambda 1e-3..3e-2 | DONE -> `results/v2/cs_val_R*_lam*.csv` |
| 23389136 | v2 eval on test_id (6 vols): zf, cs, supervised, ssdu -> `results/v2/mid_R4.csv`, `mid_R8.csv` | DONE 14:51 -- **use these for the report** |
| 23411590 | jupyter session (OOD-jupyter, partition cs) | RUNNING |

## Results so far
**v2 test_id (6 vols, equispaced mask, edge slices skipped), mean over volumes** (`results/v2/mid_R*.csv`):
| R | Method | PSNR | SSIM | NMSE |
|---|---|---|---|---|
| 4 | zero-filled | 27.33 | 0.495 | 0.058 |
| 4 | CS (lam 1e-3) | 30.23 | 0.605 | 0.032 |
| 4 | SSDU | 31.29 | 0.612 | 0.025 |
| 4 | Supervised | **34.23** | **0.887** | **0.012** |
| 8 | zero-filled | 24.44 | 0.414 | 0.122 |
| 8 | CS (lam 3e-3) | 28.38 | 0.567 | 0.051 |
| 8 | SSDU | 29.25 | 0.536 | 0.041 |
| 8 | Supervised | **30.82** | **0.845** | **0.028** |
Takeaways: supervised >> SSDU > CS > ZF in PSNR; SSDU SSIM ~ CS (R4) or below CS (R8). Network ~0.2 s/vol vs CS ~1.1 s/vol. n=6 volumes, so gaps are indicative. Caveat: 3 of 4 models were cut at epochs 26-28/30 (SSDU both under-trained slightly).
v2 CS val sweep (8 vols, mean PSNR/SSIM): R4: 1e-3 32.93/0.685 (best), 3e-3 32.55/0.660, 1e-2 31.45/0.620, 3e-2 29.89/0.590. R8: 3e-3 28.36/0.635 (best), 1e-3 28.26/0.632, 1e-2 27.50/0.622, 3e-2 26.44/0.613. Eval uses 1e-3 @R4, 3e-3 @R8.
v1 sweep (4 vols, edge slices included) gave the same best lambdas but higher absolute PSNR (34.0 @R4); not comparable with v2.
Not yet run: AXFLAIR (test_shift), random/gaussian masks (task 7), zero-shot (task 6).

## TODO for midterm (due Wed 2026-11-18)
1. [x] Training done (3/4 cut at ep 26-28, best.pt used); v2 eval 23389136 done -> `results/v2/mid_R*.csv` (v1 eval 23305020 never ran; 23308882 superseded).
2. [x] `scripts/make_report_assets.py` DONE 2026-11-18 -> `report/figs/*.png` (11 figs: dataset, masks, ESPIRiT, SSDU split, training curves, CS sweep, results bars, recon R4/R8 w/ error+ROI, PSNR-vs-time) + `report/tables/` (CPU only, ~2 min).
3. [x] Midterm report SOURCE written: `report/MIDTERM_REPORT_SOURCE.md` (IEEE 2-col, 3-5 pages per course guidelines; user will feed it to Claude Science -> Overleaf). Contains abstract, sections, tables, captions, remaining work, refs [1]-[16] ([14]-[16] added, verify). Zero-shot is implemented but NOT evaluated; stated as such.
4. [ ] Optional: multi-mask SSDU at R=8 (`train.py --mode ssdu --R 8 --n_masks 4`, ~2 h GPU) — user has not said yes/no yet.
5. [ ] Later (post-midterm): zero-shot per-scan fits (task 6), AXFLAIR + unseen-mask evaluation (task 7), final report Dec 19; presentation Dec 16.

## Log
- 2026-11-15: Located fastMRI download (done, 99 GB). Extracted 50-volume subset + splits. Fixed missing deps. Tests pass. Ran CS lambda sweep. Launched 4 training runs and queued eval. Wrote this file.
- 2026-11-15 (late): Training array 23291066: tasks 0, 2, 3 were cancelled by the HPC low-GPU-use policy at 22:32 (epochs 27/28/26 of 30); task 1 (supervised R8) completed. best.pt + log.json exist for all four runs. Eval job 23305020 is gone (never ran). Submitted CPU-only eval `scripts/eval_cpu.sbatch` (job 23308882, same commands/outputs as eval.sbatch, 6 test_id volumes) -> results/mid_R4.csv, results/mid_R8.csv.
- 2026-11-16: Made "v2" eval protocol (skip_edges=2 to match training, CS sweep on all 8 val vols, wider lambda grid). Ran v2 CS sweep (23385948) and v2 test_id eval (23389136, finished 14:51). Results table added above (supervised 34.2 dB @R4 / 30.8 @R8; SSDU 31.3 / 29.2; CS 30.2 / 28.4; ZF 27.3 / 24.4). PROGRESS.md brought up to date at 20:10 (was stale since 11-15 22:47). Next: make_report_assets.py, report draft (format/length still unanswered), multi-mask SSDU decision.
- 2026-11-18: Wrote scripts/make_report_assets.py (figs+tables in report/) and report/MIDTERM_REPORT_SOURCE.md. Extra stats: SSDU > CS on 6/6 test vols at R4 and R8 (PSNR); Supervised > SSDU on 6/6 (+2.9 dB R4, +1.6 dB R8). Caveats noted in report: supervised trained on SSIM loss (inflates SSIM gap); supervised R4 time 0.49 s likely warm-up.

## 2026-12-13 update (final stretch: presentation Dec 16, final report Dec 19)
- ENV CHANGED: `dl_hw2_venv` no longer exists. `scripts/common.sh` now uses `/scratch/zab2006/dl_p2_venv` (torch 2.7.1, py3.13) + `/scratch/zab2006/mrrecon_pylib313` (h5py, scipy, skimage, pytest). Old `mrrecon_pylib` is py3.10-only/unusable.
- `evaluate.py`: new `--vol_idx` (shards), zero-shot rows log `zs_epochs_run`, `zs_fit_seconds`. `scripts/shard_eval.sh` runs 6 volume-shards in parallel on one device and merges into `results/v3/<tag>.csv`.
- DONE (CPU job 26453840, non-zero-shot methods, test sets of 6 vols, mean PSNR/SSIM):
  - AXFLAIR (held-out contrast) R4: ZF 27.24/.446, CS 28.65/.505, SSDU 28.93/.528, Sup 31.20/.760; R8: ZF 25.99/.375, CS 28.00/.487, SSDU 27.84/.455, Sup 29.42/.716 (`results/v3/cpu_shift_flair.csv`). SSDU no longer clearly beats CS at R8 under shift.
  - Random mask R4: ZF 27.27, CS 29.98, SSDU 31.14, Sup 33.47; R8: 24.61/28.07/28.79/30.00 (`cpu_mask_random.csv`).
  - Gaussian mask R4: ZF 28.43, CS 31.19, SSDU 31.72, Sup 35.37; R8: 24.89/29.41/30.21/32.08 (`cpu_mask_gaussian.csv`).
- (SUPERSEDED, all of these finished by 2026-12-13 09:43; see 'Update 2026-12-13 15:00' below) was PENDING on GPU (QOS cap / queue): 26454389 exp_zs_id, 26454390 exp_shift (zs on AXFLAIR; h100_tandon, account torch_pr_60_tandon_advanced), 26454391 exp_mm (multi-mask SSDU, runs/ssdu_mm4_R*), 26451816 exp_masks (l40s_public, zs on random/gaussian). CPU results above make the GPU shift/mask jobs partly redundant: only the zs rows are new.
- (SUPERSEDED) NOT DONE list: zero-shot, multi-mask SSDU and v3 figures are now done, see below.

## Update 2026-12-13 15:00 — all planned experiments done; assessment vs midterm report
**Jobs finished:** 26454389 zs_id, 26454390 exp_shift, 26451816 exp_masks, 26454391 exp_mm (training, 2h52), 26501220 exp_mm_eval (CPU, 6 min -> `results/v3/mm_{id,shift_flair,mask_random,mask_gaussian}.csv`).
**Final matrix** (mean PSNR dB / SSIM, 6 test vols): `report/tables/robustness_psnr_ssim.md`, `report/figs/robustness_psnr.png`, regenerate with `source scripts/common.sh; $PY scripts/make_final_assets.py` (CPU, now includes zs + SSDU-mm4 + in-dist zs rows).
| Condition | R | ZF | CS | SSDU | SSDU-mm4 | Sup | Zero-shot |
|---|---|---|---|---|---|---|---|
| In-dist | 4 | 27.33 | 30.23 | 31.29 | 31.13 | 34.23 | 32.00 |
| In-dist | 8 | 24.44 | 28.38 | 29.25 | 29.58 | 30.82 | 30.72 |
| AXFLAIR | 4 | 27.24 | 28.65 | 28.93 | 28.87 | 31.20 | 29.51 |
| AXFLAIR | 8 | 25.99 | 28.00 | 27.84 | 27.96 | 29.42 | 28.53 |
| Random | 4 | 27.27 | 29.98 | 31.14 | 31.01 | 33.47 | 31.93 |
| Random | 8 | 24.61 | 28.07 | 28.79 | 29.04 | 30.00 | 29.84 |
| Gaussian | 4 | 28.43 | 31.19 | 31.72 | 31.54 | 35.37 | 32.72 |
| Gaussian | 8 | 24.89 | 29.41 | 30.21 | 30.51 | 32.08 | 31.62 |
Zero-shot cost: ~190 s fit (100 epochs, one fit per volume; one R8 fit early-stopped at 79) + ~60 s prep = ~250 s/vol vs 0.2 s (nets), ~1.1 s (CS).
Multi-mask SSDU: trained only 20 epochs (mm4_R4/R8, best val 0.647/0.634), so under-trained relative to the 26-30 epochs of the others. mm4 vs single-mask SSDU: R8 +0.2..+0.3 dB everywhere (and +0.05 SSIM), R4 -0.1..-0.2 dB. Differences are within volume-to-volume spread; don't over-claim.

### Assessment against the midterm report (ZuzannaBak_midterm_report (2).pdf)
Midterm Table III plan vs reality:
| Midterm item | Status |
|---|---|
| 7.1 held-out contrast, all rungs | DONE (incl. zs, mm4) |
| 7.2 unseen masks random + gaussian | DONE (incl. zs, mm4) |
| 7.3 accuracy vs per-scan time, all conditions | NOT DONE: only the v2 in-dist `fig_psnr_vs_time.png` exists; zs times are in results/v3 CSVs but no figure/table |
| 7.4 scaled backbone (more unrolls/wider, E2E sens maps) | NOT DONE, and midterm Sec. VI named it the main way to test whether capacity (34.2 dB sup. < published) limits the comparison. Caveat to state in the final report: everything is at 113k params |
| 6.2 timing protocol with warm-up + GPU sync | NOT DONE: supervised R4 0.49 s artifact still in Table II; the claim "learned arms ~5x faster than CS" rests on unsynchronized timings |
| 6.1 mentor meeting / agree scaled arch | no record in this folder |
| 8 scripts regenerating every figure/table | PARTIAL: make_final_assets.py covers robustness table/fig; recon-example figs (fig_recon_*) and results tables are still v2-only |
| Zero-shot "secondary comparison" | DONE and promoted: now the most interesting arm (direction change) |
**Direction change vs midterm.** Midterm framing: zero-shot secondary; question was "at what degree of shift does the dataset-trained supervised advantage disappear". Data now: supervised still leads zero-shot in all 8 conditions, by 1.5-2.7 dB at R4 and only 0.1-0.9 dB at R8 (R8: in-dist 0.10, random 0.16, gaussian 0.46, AXFLAIR 0.89). So the gap nearly closes at R8 in-dist, and is largest at R8 under contrast shift, i.e. there is no sign that shift erodes the supervised advantage here (AXFLAIR costs supervised 3.0/1.4 dB and zero-shot 2.5/2.2 dB at R4/R8, so zero-shot degrades slightly more at R8). Zero-shot is the best reference-free method in every condition (+0.5..+2.4 dB over CS/SSDU) at ~250 s/vol. Reframe suggestion: "what does reference-free reconstruction cost, and what does per-scan fitting buy over dataset SSL", not "when does supervision lose".
**Claims in the midterm report that no longer hold / need changing in the final:**
- "SSDU beats CS on every volume" is in-dist only. Under AXFLAIR at R8 SSDU (27.84) < CS (28.00); R4 AXFLAIR margin only 0.3 dB.
- Midterm said zero-shot "evaluated: no"; now yes. Update Table I, abstract, Sec. IV.E (K=10 splits, 20% val, 100 epochs max: confirm these match what ran, check `mrrecon/selfsup.py`).
- Abstract/Sec. VI said shift experiments "have not started".
Still-open caveats (unchanged): n=6 volumes, one seed, no CIs/paired tests; supervised trained with SSIM loss (inflates SSIM gap; zero-shot SSIM 0.58-0.73 also not comparable); 3 of 4 original models cut at ep 26-28; zero-shot early-stopped on a held-out part of the same scan; per-scan time includes ESPIRiT prep only where stated; zs uses whole volume per fit (not per slice) -- check wording.

## TODO (final stretch)
1. [ ] Timing: rerun with warm-up + cuda sync (item 6.2) and make an accuracy-vs-time figure over all conditions (7.3). Needs GPU or at least same-device timing; current zs numbers came from l40s/h100 shards of 6 parallel procs on one GPU, so times are NOT clean either.
2. [ ] Paired per-volume stats (zs vs SSDU/CS/sup) from the per-volume CSVs.
3. [ ] Decide on scaled backbone (7.4): probably not feasible before Dec 19; if skipped, say so in limitations.
4. [ ] Extend make_report_assets.py recon figs to show zs and a shift example (AXFLAIR).
5. [ ] Presentation Dec 16, final report Dec 19.
- Log 2026-12-13: all v3 GPU jobs done; mm4 eval (26501220); make_final_assets.py regenerated with zs/mm4 in in-dist row; this assessment added.

## Update 2026-12-14 — timing done, scaled models trained, scaled eval submitted
- **Clean timing DONE** (job 26501743, one process on the GPU, warm-up + CUDA sync; `results/v3/timing/id_R{4,8}.csv`, in-dist, 6 vols). Mean recon seconds: ZF 0.011, CS 1.06, supervised 0.188, SSDU 0.183, SSDU-mm4 0.183, zero-shot ~70 s (R4 71.9, R8 69.5) plus ~11-17 s ESPIRiT prep per volume. PSNR matches the earlier table (zs 32.03 / 30.53 vs 32.00 / 30.72 before: zero-shot re-fit, so slightly different). => The old supervised R4 0.49 s was a warm-up artifact; and the earlier "~250 s/vol" zero-shot figure came from 6 parallel shards on one GPU. Use ~70 s (+prep) in the final report. Only in-dist timing exists, not shift/mask conditions.
- **Scaled backbone (item 7.4) TRAINED** (job array 26501742, 15 epochs each, ~55 min/task): `runs/supervisedL_R{4,8}`, `runs/ssduL_R{4,8}` (best.pt/last.pt/log.json). Final val: supL R4 0.111, supL R8 0.220, ssduL R4 0.648, ssduL R8 0.633. Only 15 epochs, so possibly still under-trained; state this.
- **Scaled eval SUBMITTED** (CPU, job 26592824, `scripts/exp_scaled_eval.sbatch`): supL + ssduL, in-dist and AXFLAIR, R4/R8, 6 vols -> `results/v3/scaledL_id.csv`, `results/v3/scaledL_shift_flair.csv`. Not yet read.
- Still open: paired per-volume stats; recon figs with zs + AXFLAIR example; update midterm claims (SSDU>CS in-dist only); presentation Dec 16, final report Dec 19.
- **Scaled eval DONE** (26592824, 6 min; `results/v3/scaledL_{id,shift_flair}.csv`). Scaled (10 unrolls, 128 ch, 15 ep) minus base (6 vols, mean PSNR dB / SSIM). In-dist: supervised R4 34.51 vs 34.23 (+0.28, 5/6 vols, SSIM +.009); supervised R8 30.23 vs 30.82 (-0.60, 0/6 vols); SSDU R4 31.79 vs 31.29 (+0.50, 6/6); SSDU R8 29.57 vs 29.25 (+0.33, 5/6). AXFLAIR: sup R4 +0.22, sup R8 -0.32, SSDU R4 +0.41, SSDU R8 +0.33. Reading: capacity gives at most +0.2-0.5 dB, and supervised R8 gets worse (scaled got 15 epochs vs 30, so confounded). Scaled supervised R4 34.5 dB is still below published; capacity does not explain the gap. Zero-shot (30.7 at R8) vs supL R8 30.2: zero-shot now beats the scaled supervised model at R8 in-dist. Did not run timing/params for scaled models.

## Overnight 2026-12-14 (submitted 23:50)
- Job array **26645458** (`scripts/exp_night.sbatch`, l40s_public, 12 tasks, resumable by resubmitting): tasks 0-3 = scaled supervisedL/ssduL R4/R8 resumed 15->30 epochs into `runs/{supervised,ssdu}L30_R*` (removes epoch confound vs base); tasks 4-11 = base backbone 30 epochs, seeds 1 and 2 -> `runs/{supervised,ssdu}_s{1,2}_R*` (variance across seeds). Expect ~2-3 h/task once running.
- CPU eval **26645459** (afterany dependency) -> `results/v3/night_id.csv`, `night_shift_flair.csv` (methods supL30 ssduL30 sup_s1 ssdu_s1 sup_s2 ssdu_s2). If a train task fails/gets cancelled (low-GPU-use policy), resubmit the array (resumes from last.pt) and rerun the eval job.
- Note: original runs/{supervised,ssdu}_R* have no last.pt (deleted), so they cannot be resumed to 30 epochs; seeds 1/2 are the full-30-epoch replacements.
- **Extra data (2026-12-14 ~00:00):** job 26645934 (`scripts/extract_extra.sbatch`, CPU) extracts up to 30 AXT2 + 30 AXT1POST NEW volumes into `/scratch/zab2006/fastmri_brain/raw_extra` and lists them in `splits_extra.json` ("extra_train"). Original `raw/` and `splits.json` untouched; test/val sets unchanged; no AXFLAIR extracted (held-out contrast). Plan: data-scaling sweep (10/20/30/~90 train volumes, sup + SSDU, R4/R8). train.py does not yet accept extra volumes / subset size.
- **Data-scaling sweep prepared (2026-12-14/15):** `train.py` now has `--n_train_vols N` (contrast-balanced nested subset; N<=30 uses original train vols), `--extra splits_extra.json` (extra train-only vols from raw_extra). `scripts/exp_scale_data.sbatch` (`sbatch --export=ALL,N=<vols>`; 4 tasks sup/ssdu x R4/R8 -> `runs/<mode>_n<N>_R<R>`; epochs = 900/N for N<=30 so steps ~constant, 15 for N>30). Submitted N=10 and N=20 now. N=30 reference = seed runs (supervised_s1/s2...) / original. TODO after extraction: submit N=60 and N=90 (if extra vols suffice), then eval with shard_eval methods `supN<N>`/`ssduN<N>`. train.py backup: /scratch/zab2006/train.py.bak_2026-12-14.
- **Batch 1 download (2026-12-15 ~00:10):** job 26647849 (`scripts/download_batch1.sbatch`, URL in `/scratch/zab2006/fastmri_brain/.url_batch1`, link valid to ~2027-02-13) -> `brain_multicoil_train_batch_1.tar.xz` (~99 GB, ~1.5-2 h). Resumable. Not yet extracted; use only if batch-0 extras (raw_extra) are not enough.
