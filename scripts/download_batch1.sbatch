#!/bin/bash
#SBATCH --job-name=fastmri_dl1
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/scratch/zab2006/fastmri_brain/dl_batch1_%j.log
# fastMRI brain multicoil train batch 1 (URL kept in .url_batch1, not in this file). Resumable: rerun to continue.
cd /scratch/zab2006/fastmri_brain
curl -fL -C - --retry 20 --retry-delay 10 -o brain_multicoil_train_batch_1.tar.xz "$(cat .url_batch1)" && echo DOWNLOAD_OK
ls -l brain_multicoil_train_batch_1.tar.xz
