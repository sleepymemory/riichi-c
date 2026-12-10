#!/usr/bin/env bash
# bc_full 看门狗：进程意外消失 → 从 last.pt 自动续训；最多 5 次，失败后写 STUCK 标记。
set -u
cd "$(dirname "$0")/.."
OUT=build/bc_full
LOG=build/bc_full_watch.log
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
ts() { date '+%F %H:%M:%S'; }
say() { echo "[$(ts)] $*" >>"$LOG"; }
tries=0

say "watchdog start"
while true; do
  if pgrep -f "train\.bc .*--out $OUT" >/dev/null; then
    sleep 60; continue
  fi
  step=$(python3 - <<'PY' 2>/dev/null
import json
try: print(json.load(open('build/bc_full/state.json'))['step'])
except Exception: print(0)
PY
)
  say "process gone, step=$step"
  if [ "$step" -ge 1500000 ] 2>/dev/null; then say "reached stop-step 1.5M, exit"; break; fi
  if [ "$tries" -ge 5 ]; then say "too many retries, STUCK"; echo stuck > build/bc_full/STUCK; break; fi
  tries=$((tries+1))
  lr=$(python3 -c "print(1.5e-4 if $tries==1 else 3e-5)")
  say "restart #$tries lr=$lr"
  setsid nohup python3 -m train.bc --index build/houou_index_full.txt --out $OUT \
    --games 2512433 --val-games 5000 --test-games 5000 --version 3 --d 288 --layers 9 \
    --heads 4 --ff 1152 --batch 128 --lr $lr --warmup 0 --total-steps 1800000 \
    --stop-step 1500000 --cycle-hours 2 --snapshot-min 5 --val-batches 40 --compile \
    --label-smoothing 0.05 --gn-skip 5 --cool-loss 2.5 --workers 8 \
    --resume $OUT/last.pt >>build/bc_full.log 2>&1 </dev/null &
  sleep 90
  pgrep -f "train\.bc .*--out $OUT" >/dev/null && say "restart #$tries ok" || say "restart #$tries failed"
done
say "watchdog end"
