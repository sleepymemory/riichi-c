#!/bin/bash
# P0 小对照：同一 checkpoint、同一数据/lr，只差 focal 难例加权
set -e
cd "$(dirname "$0")/.."
export MORTAL_SRC="${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}"
COMMON="--resume build/bc_train/cycle-0000.pt --lr 3e-5 --total-steps 4000000 --stop-step 612167 \
  --batch 128 --workers 8 --compile --label-smoothing 0.05 --gn-skip 5 \
  --snapshot-min 5 --val-batches 40 --seed 1234"
python3 -m train.bc --out build/bc_armA $COMMON > build/bc_armA.log 2>&1
python3 -m train.bc --out build/bc_armB $COMMON --focal-gamma 0.5 > build/bc_armB.log 2>&1
echo "ARMS DONE $(date +%F' '%T)" > build/bc_arms_done.txt
