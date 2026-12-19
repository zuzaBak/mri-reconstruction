#!/bin/bash
#SBATCH --job-name=exp_scaled
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-3
#SBATCH --output=/scratch/zab2006/mrrecon_logs/scaled_%A_%a.log
# Task 7.4: scaled backbone (10 unrolls, 128 ch) for supervised and SSDU at R4/R8. Resumes from runs/*/last.pt if rerun.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
CFGS=("supervised 4" "supervised 8" "ssdu 4" "ssdu 8")
set -- ${CFGS[$SLURM_ARRAY_TASK_ID]}
$PY train.py --mode $1 --R $2 --unrolls 10 --ch 128 --epochs 15 --out runs/${1}L_R$2 --workers 6
