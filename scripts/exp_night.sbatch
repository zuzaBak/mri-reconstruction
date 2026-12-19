#!/bin/bash
#SBATCH --job-name=exp_night
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-11
#SBATCH --output=/scratch/zab2006/mrrecon_logs/night_%A_%a.log
# Overnight 2026-12-14. Tasks 0-3: scaled (L) models resumed 15->30 epochs (fixes epoch confound vs base).
# Tasks 4-11: base backbone, 30 epochs, seeds 1 and 2 (variance estimate). Resumable: rerun to continue.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
T=$SLURM_ARRAY_TASK_ID
if [ $T -lt 4 ]; then
  CFGS=("supervised 4" "supervised 8" "ssdu 4" "ssdu 8"); set -- ${CFGS[$T]}
  O=runs/${1}L30_R$2
  if [ ! -e $O/last.pt ]; then mkdir -p $O; cp runs/${1}L_R$2/last.pt runs/${1}L_R$2/log.json $O/; cp runs/${1}L_R$2/best.pt $O/; fi
  $PY train.py --mode $1 --R $2 --unrolls 10 --ch 128 --epochs 30 --out $O --workers 6
else
  CFGS=("supervised 4" "supervised 8" "ssdu 4" "ssdu 8"); I=$((T-4)); S=$((I/4+1)); set -- ${CFGS[$((I%4))]}
  $PY train.py --mode $1 --R $2 --epochs 30 --seed $S --out runs/${1}_s${S}_R$2 --workers 6
fi
