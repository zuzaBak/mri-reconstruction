#!/bin/bash
#SBATCH --job-name=exp_mm
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_mm_%j.log
# multi-mask SSDU (4 masks/slice), R4 and R8 trained concurrently on one GPU
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
for R in 4 8; do $PY train.py --mode ssdu --R $R --n_masks 4 --epochs 20 --out runs/ssdu_mm4_R$R --workers 5 > /scratch/zab2006/mrrecon_logs/mm4_R$R.log 2>&1 & done
wait
