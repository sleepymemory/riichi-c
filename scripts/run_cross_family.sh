#!/usr/bin/env bash
# 跨家族 500 局：Mortal 系权重（v4 观测 1012）通过同一个 riichienv 桥，
# 对 3×riichippo-2025，座位轮换——和“我们的学生 vs riichippo”完全同一口径。
set -u
cd "$(dirname "$0")/.."
export MORTAL_C_SO=build/librp.so
PY=~/.venvs/riichienv/bin/python
OUT=build/tour_cross
mkdir -p "$OUT"

models=(
  "m20240308_min:build/models/m20240308_mortal_min.onnx:4"
  "m20240308_best:build/models/m20240308_best_min.onnx:4"
  "mortal_582500:build/models/mortal_v4_582500.onnx:4"
  "mortal_rlrun_2026:build/models/mortal_rlrun_2026.onnx:4"
)

for spec in "${models[@]}"; do
  IFS=':' read -r name model ver <<< "$spec"
  mkdir -p "$OUT/$name"
  echo "[cross] $name start $(date +%H:%M:%S)"
  for i in 0 1 2 3 4 5 6 7; do
    seed=$((7100 + i * 13))
    nohup setsid "$PY" tools/riichienv_ours.py \
      --model "$model" --version "$ver" \
      --games 63 --seat-cycle --seed "$seed" \
      --opp riichippo --opp-model build/models/riichippo_2025.pth \
      --out "$OUT/$name/part$i" > "$OUT/$name.part$i.log" 2>&1 &
  done
  wait
  echo "[cross] $name done $(date +%H:%M:%S)"
done
echo "[cross] all done $(date +%H:%M:%S)"
