#!/bin/bash
#SBATCH --job-name=exp_data
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-3
#SBATCH --output=/scratch/zab2006/mrrecon_logs/data_%A_%a.log
# Data-scaling sweep. usage: sbatch --export=ALL,N=<train volumes> scripts/exp_scale_data.sbatch
# 4 tasks = {supervised,ssdu} x R{4,8} ... order below. N<=30: contrast-balanced nested subset of the original 30 train vols,
# epochs chosen so total optimizer steps ~ constant (30 ep x 30 vols ~ 900 vol-epochs; N=10 -> 90 ep, N=20 -> 45 ep).
# N>30 needs --extra (extra volumes); 15 epochs (more steps than N=30 already). Output runs/<mode>_n<N>_R<R>. Resumable.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
: ${N:?set N}
CFGS=("supervised 4" "supervised 8" "ssdu 4" "ssdu 8"); set -- ${CFGS[$((SLURM_ARRAY_TASK_ID%4))]}
EP=$((900/N)); [ $N -gt 30 ] && EP=15
EXTRA=""; [ $N -gt 30 ] && EXTRA="--extra /scratch/zab2006/fastmri_brain/splits_extra.json"
$PY train.py --mode $1 --R $2 --n_train_vols $N $EXTRA --epochs $EP --out runs/${1}_n${N}_R$2 --workers 6
