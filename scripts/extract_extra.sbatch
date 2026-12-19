#!/bin/bash
#SBATCH --job-name=extract_extra
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/extract_extra_%j.log
# Extra train-only volumes (60 max) into raw_extra/; original raw/ and splits.json are not modified.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
D=/scratch/zab2006/fastmri_brain
$PY scripts/extract_extra.py $D/brain_multicoil_train_batch_0.tar.xz $D/raw_extra $D/raw $D/splits_extra.json && echo EXTRACT_OK
