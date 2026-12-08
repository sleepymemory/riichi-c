#!/usr/bin/env bash
# 500 局 vs 教师 v3：拆成 4 进程 × 125 局（不同 seed 起点），避免单进程大批次卡死。
set -u
cd "$(dirname "$0")/.."
export MORTAL_SRC=$HOME/repo/Mortal/Mortal
OUT=build/vs500
mkdir -p "$OUT"

run() {
  local name=$1; shift
  mkdir -p "$OUT/$name/logs"
  echo "[vs500] $name start $(date +%H:%M:%S)"
  for i in 0 1 2 3; do
    local seed=$((10000 + i * 1000))
    nohup setsid python3 -m train.play_vs "$@" --version 4 --games 125 --seed "$seed" \
      --log-dir "$OUT/$name/logs/p$i" > "$OUT/$name.p$i.log" 2>&1 &
  done
  wait
  echo "[vs500] $name done $(date +%H:%M:%S)"
}

run m20240308_min --student build/models/m20240308_mortal_min.onnx --teacher build/models/mortal_v3.pth
run ensemble_20240308 --ensemble build/models/m20240308_mortal_min.onnx,build/models/m20240308_best_min.onnx --teacher build/models/mortal_v3.pth
run mortal_rlrun_2026 --student build/models/mortal_rlrun_2026.onnx --teacher build/models/mortal_v3.pth
run student_v4 --student build/models/student_v4.onnx --teacher build/models/mortal_v3.pth
echo "[vs500] all done $(date +%H:%M:%S)"
