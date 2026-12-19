#!/bin/bash
#SBATCH --job-name=pres_zs_cpu
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cs
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/zab2006/mrrecon_logs/pres_zs_cpu_%j.log
# CPU fallback for the zero-shot snapshot runs (GPU queue was stuck). 4 processes x 6 threads.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
export OMP_NUM_THREADS=6
for cfg in "t2 file_brain_AXT2_205_2050244.h5" "flair file_brain_AXFLAIR_202_6000421.h5"; do set -- $cfg
  for R in 8 4; do $PY presentation/dump_recons.py --stage zs --tag $1 --file $2 --R $R > /scratch/zab2006/mrrecon_logs/pres_zs_$1_R$R.log 2>&1 & done
done
wait
