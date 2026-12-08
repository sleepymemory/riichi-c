#!/usr/bin/env bash
# v4 学生的一轮 DAgger：自对弈生成 → 混合语料 → 从旧学生继续蒸馏 → 导出 → 1v3 评测。
#
# 用法：
#   bash scripts/run_dagger_v4.sh
#   GAMES=2048 STEPS=15000 bash scripts/run_dagger_v4.sh
#
# 环境变量：
#   CKPT     起始学生（默认 build/distill_v4_best/final.pt）
#   TEACHER  教师（默认 20240308 best_min 的 .pth）
#   INIT     蒸馏起点（默认同 CKPT）
#   NEW_LOGS 新自对弈日志目录（默认 build/dagger_v4_1）
#   OUT      新蒸馏输出（默认 build/distill_v4_d1）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export PYTHONUNBUFFERED=1

CKPT=${CKPT:-build/distill_v4_best/final.pt}
TEACHER=${TEACHER:-build/models/model_v4_20240308_best_min.pth}
GAMES=${GAMES:-4096}
STEPS=${STEPS:-20000}
INIT=${INIT:-$CKPT}
NEW_LOGS=${NEW_LOGS:-build/dagger_v4_1}
OUT=${OUT:-build/distill_v4_d1}
CONC=${CONC:-128}
BATCH=${BATCH:-256}
WORKERS=${WORKERS:-8}
BASE=${BASE:-build/dagger3}

echo "[1/6] 生成 ${GAMES} 局 -> ${NEW_LOGS}"
python3 -m train.rl.gen --model "$CKPT" --out "$NEW_LOGS" --games "$GAMES" \
    --n-games "$CONC" --version 4 --gzip-level 1

echo "[2/6] 混合语料 ${BASE} + ${NEW_LOGS}"
MIX="build/mix_v5"
rm -rf "$MIX" && mkdir -p "$MIX"
n=0
for f in "$BASE"/*.json.gz "$NEW_LOGS"/*.json.gz; do
    [[ -e "$f" ]] || continue
    ln -s "$(readlink -f "$f")" "$MIX/$(printf '%06d' "$n")_$(basename "$f")"
    n=$((n + 1))
done
echo "       混合 ${n} 局"

echo "[3/6] 蒸馏 ${STEPS} 步"
python3 -m train.distill --logs "$MIX" --teacher "$TEACHER" --version 4 \
    --epochs 2 --max-steps "$STEPS" --batch "$BATCH" --workers "$WORKERS" \
    --eval-games 64 --eval-every 3000 --save-every 5000 --init "$INIT" \
    --d 288 --layers 9 --heads 4 --ff 1152 --buffer 4096 --out "$OUT"

echo "[4/6] 导出 ONNX"
python3 -m train.export_onnx --ckpt "$OUT/final.pt" --out build/models/student_v5.onnx

echo "[5/6] 1v3 vs ${TEACHER}（200 局，v4）"
python3 -m train.play_vs --student build/models/student_v5.onnx \
    --teacher "$TEACHER" --version 4 --games 200 \
    --log-dir build/vs_v5_200 > build/vs_v5_200.log 2>&1 || true

echo "[6/6] 完成：$(tail -1 build/vs_v5_200.log 2>/dev/null || echo '评测日志缺失')"
