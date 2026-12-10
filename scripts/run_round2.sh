#!/usr/bin/env bash
# Round 2：结果（点数）加权 BC —— 检验“学赢家/远离输家”是否有效
#   P2/P5/P10: w = exp(clip((score-25000)/1000/beta, -3, 3))
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=build/round2.log
: > "$LOG"
run() {
  name=$1; shift
  echo "===== $name $(date +%F' '%T) =====" | tee -a "$LOG"
  if [ -f "build/arm_$name/eval_done" ]; then echo "skip $name (done)"; return; fi
  bash scripts/run_arm.sh "$name" "$@" 2>&1 | tee -a "$LOG"
  touch "build/arm_$name/eval_done" 2>/dev/null || true
}
TOTAL=2050000 STOP=2050000 run point_b2 --point-beta 2
TOTAL=2050000 STOP=2050000 run point_b5 --point-beta 5
TOTAL=2050000 STOP=2050000 run point_b10 --point-beta 10
echo "ROUND2_ALL_DONE $(date +%F' '%T)" | tee -a "$LOG"
