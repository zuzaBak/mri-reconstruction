#!/bin/bash
#SBATCH --job-name=exp_scaled_eval
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_scaled_eval_%j.log
# Evaluate the scaled (L) supervised + SSDU models: in-dist and AXFLAIR shift, R4/R8, 6 vols. CPU only.
cd "/home/zab2006/MR Image Reconstruction"
export OMP_NUM_THREADS=4
scripts/shard_eval.sh scaledL_id test_id equispaced "supL ssduL"
scripts/shard_eval.sh scaledL_shift_flair test_shift equispaced "supL ssduL"
