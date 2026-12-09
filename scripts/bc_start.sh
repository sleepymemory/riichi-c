#!/usr/bin/env bash
# 启动/重启 BC 主线训练（从 build/bc_train 的 checkpoint 续训）。
# 用法：bash scripts/bc_start.sh [额外参数...]
#   bash scripts/bc_start.sh                       # 正常续训（默认 good-backup 或 last）
#   RESUME=build/bc_train/last.pt bash scripts/bc_start.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MORTAL_SRC="${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}"

OUT=build/bc_train
if [ -f "$OUT/last.pt" ]; then
  RESUME="${RESUME:-$OUT/last.pt}"
else
  RESUME="${RESUME:-$OUT/good-backup.pt}"
fi

# 已经在跑就不重复起
if pgrep -f "^python3 -m train.bc" >/dev/null; then
  echo "already running: $(pgrep -f '^python3 -m train.bc' | head -1)"
  exit 0
fi

nohup setsid python3 -m train.bc \
  --out "$OUT" --resume "$RESUME" \
  --lr 4e-5 --total-steps 1150000 --compile \
  --workers 12 --buffer 4096 --cycle-hours 2 --snapshot-min 10 \
  --aux-weight 0.1 --gn-skip 8 --cool-loss 1.5 \
  "$@" >> build/bc_train.log 2>&1 < /dev/null &
sleep 8
echo "started pid=$(pgrep -f '^python3 -m train.bc' | head -1) resume=$RESUME"
tail -2 build/bc_train.log
