#!/bin/bash
#SBATCH --job-name=exp_shift
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_shift_%j.log
cd "/home/zab2006/MR Image Reconstruction"
scripts/shard_eval.sh shift_flair test_shift equispaced "zf cs sup ssdu zs"
