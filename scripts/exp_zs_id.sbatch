#!/bin/bash
#SBATCH --job-name=exp_zs_id
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_zs_id_%j.log
cd "/home/zab2006/MR Image Reconstruction"
scripts/shard_eval.sh zs_id test_id equispaced "zs"
