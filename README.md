# Zero-Shot and Self-Supervised Physics-Driven Deep Learning for Accelerated MR Reconstruction

ECE-GY 6123 Image and Video Processing (NYU Tandon, Fall 2026), Zuzanna Bak.

One shared unrolled (MoDL-style, 113k-parameter) multi-coil network is trained three ways: supervised, self-supervised (SSDU) and zero-shot (one scan). Zero-filled and l1-wavelet CS-SENSE are the baselines. Evaluation: fastMRI brain, R = 4 and 8, in-distribution, held-out contrast (AXFLAIR) and unseen masks (random, Gaussian).

## Layout
- `mrrecon/`: library (data, ESPIRiT, masks, SENSE operators, metrics, baselines, unrolled net, SSDU / zero-shot).
- `train.py`, `evaluate.py`: training (`--mode supervised|ssdu`) and evaluation (`zf`, `cs`, `ckpt:<path>`, `zs`).
- `scripts/`: Slurm drivers for every experiment, plus `make_final_report_figs.py` (all final-report figures and tables).
- `results/`: per-volume result CSVs (`v2/` in-distribution, `v3/` shift, masks, zero-shot, timing, scaled, seeds).
- `runs/*/best.pt`, `log.json`: trained checkpoints and training logs.
- `report/`: midterm and final report sources, figures, tables. `presentation/`: talk script and slide builders.
- `tests/`: unit and end-to-end tests. `PROGRESS.md`, `PROJECT_SUMMARY_FOR_LLMS.md`: full project log and summary.

## Data
fastMRI brain multi-coil data (https://fastmri.med.nyu.edu/) is not included and cannot be redistributed; request it from NYU. Paths are set in `scripts/common.sh` (cluster-specific; edit for your machine).

## Reproduce figures
`source scripts/common.sh; $PY scripts/make_final_report_figs.py` (CPU, about 1 minute, uses `results/`; the qualitative figure also needs `presentation/data/*.npz`, which are not in the repo).
