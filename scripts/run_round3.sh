#!/usr/bin/env bash
# Round 3：组合与长度验证
#   combo : rank 加权 + point beta 5（150k 步）
#   long  : rank 加权 + 600k 步（验证"多训能不能继续涨"）
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=build/round3.log
: > "$LOG"
run() {
  name=$1; shift
  echo "===== $name $(date +%F' '%T) =====" | tee -a "$LOG"
  if [ -f "build/arm_$name/eval_done" ]; then echo "skip $name (done)"; return; fi
  bash scripts/run_arm.sh "$name" "$@" 2>&1 | tee -a "$LOG"
  touch "build/arm_$name/eval_done" 2>/dev/null || true
}
TOTAL=2050000 STOP=2050000 run combo --rank-weights 1,0.7,0.35,0.15 --point-beta 5
TOTAL=2500000 STOP=2500000 run long_rank --rank-weights 1,0.7,0.35,0.15
echo "ROUND3_ALL_DONE $(date +%F' '%T)" | tee -a "$LOG"
