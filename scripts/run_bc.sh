#!/usr/bin/env bash
# 天凤人类牌谱 BC 训练启动脚本（后台常驻）。
# 用法：
#   GAMES=500000 OUT=build/bc_train bash scripts/run_bc.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MORTAL_SRC="${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}"
GAMES="${GAMES:-500000}"
OUT="${OUT:-build/bc_train}"
BATCH="${BATCH:-256}"
WORKERS="${WORKERS:-12}"
CYCLE_HOURS="${CYCLE_HOURS:-2}"
LR="${LR:-2e-4}"
mkdir -p "$OUT"
echo "[run_bc] games=$GAMES out=$OUT batch=$BATCH workers=$WORKERS cycle=${CYCLE_HOURS}h"
nohup setsid python3 -m train.bc \
  --out "$OUT" --games "$GAMES" --val-games 2000 --test-games 2000 \
  --batch "$BATCH" --workers "$WORKERS" --cycle-hours "$CYCLE_HOURS" \
  --snapshot-min 30 --lr "$LR" \
  > "$OUT.log" 2>&1 < /dev/null &
echo "[run_bc] pid=$! log=$OUT.log"
