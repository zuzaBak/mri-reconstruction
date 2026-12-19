#!/bin/bash
#SBATCH --job-name=mr_eval2
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/eval_v2_%j.log
# v2 test eval: edge slices skipped (skip_edges=2, same as training); lambdas from the v2 val sweep.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
mkdir -p results/v2
$PY evaluate.py --methods zf cs ckpt:runs/supervised_R4/best.pt ckpt:runs/ssdu_R4/best.pt --R 4 --cs_lam 1e-3 --split test_id --out results/v2/mid_R4.csv
$PY evaluate.py --methods zf cs ckpt:runs/supervised_R8/best.pt ckpt:runs/ssdu_R8/best.pt --R 8 --cs_lam 3e-3 --split test_id --out results/v2/mid_R8.csv
