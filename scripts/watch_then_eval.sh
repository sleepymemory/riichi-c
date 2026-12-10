#!/usr/bin/env bash
# 等 2ep 训练进程退出且 run_2ep.sh 收尾后，跑修正版评测链。
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=build/2ep_watch_eval.log
echo "[watch-eval] start $(date '+%F %T')" >> "$LOG"
while :; do
  if ! pgrep -f 'python3 -m train[.]bc' >/dev/null 2>&1 \
     && grep -q '\[2ep\] all done' build/bc_2ep.log 2>/dev/null; then
    echo "[watch-eval] training finished, run eval $(date '+%T')" >> "$LOG"
    bash scripts/eval_2ep.sh
    echo "[watch-eval] eval exit=$? $(date '+%T')" >> "$LOG"
    exit 0
  fi
  sleep 30
done
