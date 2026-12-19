#!/bin/bash
#SBATCH --job-name=fastmri_dl
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/scratch/zab2006/fastmri_brain/dl_%j.log
cd /scratch/zab2006/fastmri_brain
curl -fL -C - --retry 20 --retry-delay 10 -o brain_multicoil_train_batch_0.tar.xz "$(cat .url_batch0)" && echo DOWNLOAD_OK
ls -l brain_multicoil_train_batch_0.tar.xz
