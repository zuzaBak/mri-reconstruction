#!/bin/bash
#SBATCH --job-name=exp_masks
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_masks_%j.log
cd "/home/zab2006/MR Image Reconstruction"
for mk in random gaussian; do scripts/shard_eval.sh mask_$mk test_id $mk "zf cs sup ssdu zs"; done
