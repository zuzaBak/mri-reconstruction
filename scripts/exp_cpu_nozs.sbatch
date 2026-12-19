#!/bin/bash
#SBATCH --job-name=exp_cpu
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/exp_cpu_%j.log
# CPU fallback while GPU queue is pending: non-zero-shot methods (zf, cs, supervised, ssdu) on shift + unseen masks.
cd "/home/zab2006/MR Image Reconstruction"
export OMP_NUM_THREADS=4
scripts/shard_eval.sh cpu_shift_flair test_shift equispaced "zf cs sup ssdu"
for mk in random gaussian; do scripts/shard_eval.sh cpu_mask_$mk test_id $mk "zf cs sup ssdu"; done
