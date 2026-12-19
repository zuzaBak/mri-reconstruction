#!/bin/bash
#SBATCH --job-name=mr_cssweep
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/cssweep_%j.log
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
for lam in 1e-4 3e-4 1e-3 3e-3 1e-2; do for R in 4 8; do
  $PY evaluate.py --methods cs --cs_lam $lam --R $R --split val --max_vols 4 --out results/cs_val_R${R}_lam${lam}.csv
done; done
