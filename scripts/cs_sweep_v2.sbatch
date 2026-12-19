#!/bin/bash
#SBATCH --job-name=mr_cs2
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/cssweep2_%j.log
# v2 CS lambda sweep: all 8 val volumes, edge slices skipped (skip_edges=2), wider lambda grid.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
mkdir -p results/v2
for lam in 1e-3 3e-3 1e-2 3e-2; do for R in 4 8; do
  $PY evaluate.py --methods cs --cs_lam $lam --R $R --split val --out results/v2/cs_val_R${R}_lam${lam}.csv
done; done
