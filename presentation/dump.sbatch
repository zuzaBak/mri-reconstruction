#!/bin/bash
#SBATCH --job-name=pres_dump
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/pres_dump_%j.log
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
export OMP_NUM_THREADS=12
$PY presentation/dump_recons.py --tag t2 --file file_brain_AXT2_205_2050244.h5 &
$PY presentation/dump_recons.py --tag flair --file file_brain_AXFLAIR_202_6000421.h5 &
wait
