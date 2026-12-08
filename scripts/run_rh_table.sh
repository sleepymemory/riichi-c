#!/usr/bin/env bash
# 异质牌桌：4 个座位各放一个不同引擎，每局轮换座位。
# 8 进程 × 25 局 = 200 局（每进程独立 seed）。
set -u
cd "$(dirname "$0")/.."
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
PY=${PY:-$HOME/.venvs/riichienv/bin/python}
AGENTS=${AGENTS:-"m:build/models/student_v4.onnx:v3,m:build/models/m20240308_mortal_min.onnx:v4,m:build/models/20240308_best.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth"}
GAMES=${GAMES:-25}
OUT=${OUT:-build/rh_table_run1}
mkdir -p "$OUT"
pids=()
for i in $(seq 1 8); do
  "$PY" tools/rh_table.py --agents "$AGENTS" --games "$GAMES" --seed "$i" \
      --out "$OUT/p$i" > "$OUT/p$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "done fail=$fail" > "$OUT/DONE"
