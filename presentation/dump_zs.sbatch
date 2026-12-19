#!/bin/bash
#SBATCH --job-name=pres_zs
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/pres_zs_%j.log
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
$PY presentation/dump_recons.py --stage zs --tag t2 --file file_brain_AXT2_205_2050244.h5 &
$PY presentation/dump_recons.py --stage zs --tag flair --file file_brain_AXFLAIR_202_6000421.h5 &
wait
