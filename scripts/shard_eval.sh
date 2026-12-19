#!/bin/bash
# usage: shard_eval.sh <tag> <split> <mask> "<methods>" [R list]
# Runs one evaluate.py process per volume (6 in parallel on ONE GPU -> high utilisation), then merges CSVs.
source "/home/zab2006/MR Image Reconstruction/scripts/common.sh"
TAG=$1; SPLIT=$2; MASK=$3; METHODS=$4; RS=${5:-"4 8"}
D=results/v3/$TAG; mkdir -p $D
for R in $RS; do
  LAM=1e-3; [ $R = 8 ] && LAM=3e-3
  M=""; for m in $METHODS; do case $m in sup) M="$M ckpt:runs/supervised_R$R/best.pt";; supL) M="$M ckpt:runs/supervisedL_R$R/best.pt";; ssduL) M="$M ckpt:runs/ssduL_R$R/best.pt";; ssdu) M="$M ckpt:runs/ssdu_R$R/best.pt";; mm) M="$M ckpt:runs/ssdu_mm4_R$R/best.pt";; supN*) M="$M ckpt:runs/supervised_n${m#supN}_R$R/best.pt";; ssduN*) M="$M ckpt:runs/ssdu_n${m#ssduN}_R$R/best.pt";; supL30) M="$M ckpt:runs/supervisedL30_R$R/best.pt";; ssduL30) M="$M ckpt:runs/ssduL30_R$R/best.pt";; sup_s1) M="$M ckpt:runs/supervised_s1_R$R/best.pt";; sup_s2) M="$M ckpt:runs/supervised_s2_R$R/best.pt";; ssdu_s1) M="$M ckpt:runs/ssdu_s1_R$R/best.pt";; ssdu_s2) M="$M ckpt:runs/ssdu_s2_R$R/best.pt";; *) M="$M $m";; esac; done
  for i in 0 1 2 3 4 5; do
    [ -s $D/R${R}_v$i.csv ] && continue
    $PY evaluate.py --methods $M --R $R --cs_lam $LAM --split $SPLIT --mask $MASK --vol_idx $i --out $D/R${R}_v$i.csv > $D/R${R}_v$i.log 2>&1 &
  done
  wait
done
$PY - <<PY
import glob,csv
rows=[]
for f in sorted(glob.glob("$D/R*_v*.csv")): rows+=list(csv.DictReader(open(f)))
keys=list(dict.fromkeys(k for r in rows for k in r))
w=csv.DictWriter(open("results/v3/$TAG.csv","w",newline=""),fieldnames=keys,restval=""); w.writeheader(); w.writerows(rows); print(len(rows),"rows merged")
PY
