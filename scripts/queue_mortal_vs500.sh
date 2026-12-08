#!/usr/bin/env bash
# 等 riichippo 锦标赛跑完，再跑 Mortal 家族 500 局（避免 CPU 争抢）。
set -u
cd "$(dirname "$0")/.."
while pgrep -f 'tools/riichienv_ours[.]py' > /dev/null; do
  sleep 60
done
echo "[queue] tournament finished, start mortal vs500 $(date +%H:%M:%S)" >> build/vs500.log
bash scripts/run_mortal_vs500.sh >> build/vs500.log 2>&1
