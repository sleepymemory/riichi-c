#!/usr/bin/env bash
# Round 1：目标函数对照（同一初始点 cycle-0000，各再训 300k 步、固定 lr 下限 5e-5）
#   A control   : 纯 CE（对照，验证 300k 微调本身不掉点）
#   B weighted  : 按终局顺位加权 CE (1 / 0.7 / 0.35 / 0.15)
#   C filtered0 : 只用终局第一名座位的决策（过滤式 BC）
#   D aux05     : 顺位辅助头权重 0.1 -> 0.5
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=build/round1.log
: > "$LOG"
run() {
  name=$1; shift
  echo "===== $name $(date +%F' '%T) =====" | tee -a "$LOG"
  if [ -f "build/arm_$name/eval_done" ]; then echo "skip $name (done)"; return; fi
  bash scripts/run_arm.sh "$name" "$@" 2>&1 | tee -a "$LOG"
  touch "build/arm_$name/eval_done" 2>/dev/null || true
}
run control
run weighted --rank-weights 1,0.7,0.35,0.15
run filtered0 --filter-rank 0
run aux05 --aux-weight 0.5
echo "ROUND1_ALL_DONE $(date +%F' '%T)" | tee -a "$LOG"
