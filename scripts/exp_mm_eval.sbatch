#!/bin/bash
#SBATCH --job-name=exp_mm_eval
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_mm_eval_%j.log
# Multi-mask SSDU (ssdu_mm4_R*) on all four test conditions (CPU).
cd "/home/zab2006/MR Image Reconstruction"
export OMP_NUM_THREADS=4
scripts/shard_eval.sh mm_id test_id equispaced "mm"
scripts/shard_eval.sh mm_shift_flair test_shift equispaced "mm"
for mk in random gaussian; do scripts/shard_eval.sh mm_mask_$mk test_id $mk "mm"; done
