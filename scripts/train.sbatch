#!/bin/bash
#SBATCH --job-name=mr_train
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --array=0-3
#SBATCH --output=/scratch/zab2006/mrrecon_logs/train_%A_%a.log
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
CFGS=("supervised 4" "supervised 8" "ssdu 4" "ssdu 8")
set -- ${CFGS[$SLURM_ARRAY_TASK_ID]}
$PY train.py --mode $1 --R $2 --out runs/$1_R$2 --workers 5
