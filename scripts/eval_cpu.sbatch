#!/bin/bash
#SBATCH --job-name=mr_eval_cpu
#SBATCH --account=torch_pr_60_general
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/eval_cpu_%j.log
# CPU copy of eval.sbatch (the GPU eval job was lost with the cancelled training array). Same commands and outputs, no GPU requested.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
export OMP_NUM_THREADS=8
$PY evaluate.py --methods zf cs ckpt:runs/supervised_R4/best.pt ckpt:runs/ssdu_R4/best.pt --R 4 --cs_lam 1e-3 --split test_id --out results/mid_R4.csv
$PY evaluate.py --methods zf cs ckpt:runs/supervised_R8/best.pt ckpt:runs/ssdu_R8/best.pt --R 8 --cs_lam 3e-3 --split test_id --out results/mid_R8.csv
