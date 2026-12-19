#!/bin/bash
#SBATCH --job-name=exp_night_eval
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_night_eval_%j.log
# Evaluate overnight models (in-dist + AXFLAIR, equispaced, R4/R8, 6 vols). CPU only.
cd "/home/zab2006/MR Image Reconstruction"
export OMP_NUM_THREADS=4
M="supL30 ssduL30 sup_s1 ssdu_s1 sup_s2 ssdu_s2"
scripts/shard_eval.sh night_id test_id equispaced "$M"
scripts/shard_eval.sh night_shift_flair test_shift equispaced "$M"
