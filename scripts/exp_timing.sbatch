#!/bin/bash
#SBATCH --job-name=exp_timing
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_timing_%j.log
# Task 6.2: clean timing protocol. ONE process alone on the GPU, warm-up pass, CUDA sync (Timer), 6 test_id volumes, all methods incl. zero-shot.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
mkdir -p results/v3/timing; nvidia-smi --query-gpu=name --format=csv,noheader
for R in 4 8; do
  LAM=1e-3; [ $R = 8 ] && LAM=3e-3
  $PY evaluate.py --warmup --methods zf cs ckpt:runs/supervised_R$R/best.pt ckpt:runs/ssdu_R$R/best.pt ckpt:runs/ssdu_mm4_R$R/best.pt zs \
     --R $R --cs_lam $LAM --split test_id --out results/v3/timing/id_R$R.csv
done
