#!/usr/bin/env bash
# 500 局：Mortal 家族（含 2026 新权重、20240308 权重、双模型集成）vs 教师 v3。
# 上游 arena 的 py_vs_py 每 seed 四个座位各打一局，天然座位平衡。
set -u
cd "$(dirname "$0")/.."
export MORTAL_SRC=$HOME/repo/Mortal/Mortal
PY=python3
OUT=build/vs500
mkdir -p "$OUT"

run() {
  local name=$1; shift
  if [ -f "$OUT/$name/result.json" ]; then
    echo "[vs500] $name exists, skip"; return
  fi
  echo "[vs500] $name start $(date +%H:%M:%S)"
  $PY -m train.play_vs "$@" --version 4 --games 500 --log-dir "$OUT/$name/logs" \
    > "$OUT/$name.log" 2>&1
  mv "$OUT/$name/logs/result.json" "$OUT/$name/result.json" 2>/dev/null || true
  echo "[vs500] $name done $(date +%H:%M:%S)"
}

run mortal_20240308_min --student build/models/m20240308_mortal_min.onnx --teacher build/models/mortal_v3.pth
run mortal_20240308_best --student build/models/m20240308_best_min.onnx --teacher build/models/mortal_v3.pth
run ensemble_20240308 --ensemble build/models/m20240308_mortal_min.onnx,build/models/m20240308_best_min.onnx --teacher build/models/mortal_v3.pth
run mortal_582500 --student build/models/mortal_v4_582500.onnx --teacher build/models/mortal_v3.pth
run mortal_rlrun_2026 --student build/models/mortal_rlrun_2026.onnx --teacher build/models/mortal_v3.pth
run student_v4 --student build/models/student_v4.onnx --teacher build/models/mortal_v3.pth
echo "[vs500] all done $(date +%H:%M:%S)"
