#!/usr/bin/env bash
# 一轮“生成 → CQL 训练”的流水线。用法：
#   bash train/rl/run_round.sh 1 [games] [steps]
# 产物：build/rl_logs/iterN/*.json.gz、build/rl_runN/final.pt
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

ROUND="${1:-1}"
GAMES="${2:-4096}"
STEPS="${3:-12000}"
CONC=128
INIT="${INIT:-build/distill_big5/final.pt}"
LOG_DIR="build/rl_logs/iter${ROUND}"
OUT_DIR="build/rl_run${ROUND}"

if [[ ! -f build/librp.so ]]; then
    echo "[run_round] build/librp.so 不存在，先 make lib" >&2
    exit 1
fi
if [[ ! -f "$INIT" ]]; then
    echo "[run_round] 初始化检查点不存在: $INIT" >&2
    exit 1
fi
mkdir -p "$LOG_DIR" "$OUT_DIR"

echo "[run_round] stage 1/2: 生成 $GAMES 局 -> $LOG_DIR"
python3 -m train.rl.gen \
    --model "$INIT" \
    --out "$LOG_DIR" \
    --games "$GAMES" \
    --n-games "$CONC" \
    --version 3 \
    --temperature 1.0 \
    --gzip-level 1 \
    2>&1 | tee "$LOG_DIR/gen.log"

echo "[run_round] stage 2/2: CQL $STEPS 步 -> $OUT_DIR"
python3 -m train.rl.train_rl \
    --logs "$LOG_DIR" \
    --init "$INIT" \
    --out "$OUT_DIR" \
    --version 3 \
    --epochs 4 \
    --batch 256 \
    --workers 6 \
    --max-steps "$STEPS" \
    --cql-weight 1.0 \
    --save-every 2000 \
    --eval-every 2000 \
    2>&1 | tee "$OUT_DIR/train.log"

echo "[run_round] done: $OUT_DIR/final.pt"
echo "[run_round] 评测： python3 -m train.play_vs --student <导出的onnx> --teacher build/models/mortal_v3.pth --games 200"
echo "[run_round] 导出： python3 -m train.export_onnx --ckpt $OUT_DIR/final.pt --out $OUT_DIR/student.onnx --version 3"
