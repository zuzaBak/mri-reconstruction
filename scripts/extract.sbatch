#!/bin/bash
#SBATCH --job-name=fastmri_extract
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/zab2006/fastmri_brain/extract_%j.log
cd "/home/zab2006/MR Image Reconstruction"
/scratch/zab2006/dl_hw2_venv/bin/python scripts/extract_subset.py \
  /scratch/zab2006/fastmri_brain/brain_multicoil_train_batch_0.tar.xz \
  /scratch/zab2006/fastmri_brain/raw \
  /scratch/zab2006/fastmri_brain/splits.json && echo EXTRACT_OK
