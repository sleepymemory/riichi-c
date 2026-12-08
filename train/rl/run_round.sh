#!/usr/bin/env bash
# 一轮“生成 → CQL 训练 → 导出 → 1v3 评测 → 记账”的完整流水线。
#
# 用法：
#   bash train/rl/run_round.sh <round> [games] [steps]
#
# 常用环境变量：
#   INIT=build/rl_run1/final.pt        从哪继续（默认蒸馏 student_v4）
#   TEACHER=build/models/mortal_v3.pth 1v3 的对手
#   RUN_NAME=rl2b                      不覆盖同名 run
#   EXTRA_LOGS=build/rl_logs/iter1     把上一轮日志也并进来（软链，不复制）
#   TEMPERATURE=1.0                    采样温度（1.0 = 按 q softmax）
#
# 产物：
#   build/rl_logs/iterN/*.json.gz   本轮自对弈日志
#   build/rl_runN/{step-*.pt,final.pt,student.onnx}
#   runs/<RUN_NAME>/                config/metrics/saves/card（复盘用）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

ROUND="${1:-1}"
GAMES="${2:-4096}"
STEPS="${3:-12000}"
CONC="${CONC:-128}"
INIT="${INIT:-build/distill_big5/final.pt}"
TEACHER="${TEACHER:-build/models/mortal_v3.pth}"
EVAL_GAMES="${EVAL_GAMES:-200}"
LR="${LR:-1e-5}"
TD_W="${TD_W:-0.2}"
CQL_W="${CQL_W:-0.3}"
ANCHOR="${ANCHOR:-0.2}"
REWARD="${REWARD:-grp}"
RUN_NAME="${RUN_NAME:-rl${ROUND}}"
LOG_DIR="build/rl_logs/iter${ROUND}"
OUT_DIR="build/rl_run${ROUND}"
RUN_DIR="runs/${RUN_NAME}"

# trainer/导出器需要 Mortal 源码（读取 Brain/DQN 定义与配置）
if [[ -z "${MORTAL_SRC:-}" && -d "$HOME/repo/Mortal/Mortal" ]]; then
    export MORTAL_SRC="$HOME/repo/Mortal/Mortal"
fi
TRAIN_LOGS="$LOG_DIR"

if [[ ! -f build/librp.so ]]; then
    echo "[run_round] build/librp.so 不存在，先 make lib" >&2
    exit 1
fi
if [[ ! -f "$INIT" ]]; then
    echo "[run_round] 初始化检查点不存在: $INIT" >&2
    exit 1
fi
mkdir -p "$LOG_DIR" "$OUT_DIR" "$RUN_DIR"

# 可选：把历史轮次日志并入训练集（软链，避免复制几十 GB）
if [[ -n "${EXTRA_LOGS:-}" ]]; then
    MIX="build/rl_mix/r${ROUND}"
    rm -rf "$MIX" && mkdir -p "$MIX"
    n=0
    for f in "$LOG_DIR"/*.json.gz ${EXTRA_LOGS}/*.json.gz; do
        [[ -e "$f" ]] || continue
        ln -s "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$MIX/$(printf '%06d' "$n")_$(basename "$f")"
        n=$((n + 1))
    done
    TRAIN_LOGS="$MIX"
    echo "[run_round] 训练集 = ${TRAIN_LOGS}（${n} 局）"
fi

echo "[run_round] run=${RUN_NAME} round=${ROUND} games=${GAMES} steps=${STEPS}"
echo "[run_round] stage 1/4: 生成 -> ${LOG_DIR}"
python3 -m train.rl.gen \
    --model "$INIT" \
    --out "$LOG_DIR" \
    --games "$GAMES" \
    --n-games "$CONC" \
    --version 3 \
    --temperature "${TEMPERATURE:-1.0}" \
    --gzip-level 1 \
    2>&1 | tee "$RUN_DIR/gen.log"

echo "[run_round] stage 2/4: CQL ${STEPS} 步 -> ${OUT_DIR}"
python3 -m train.rl.train_rl \
    --logs "$TRAIN_LOGS" \
    --init "$INIT" \
    --out "$OUT_DIR" \
    --version 3 \
    --epochs 4 \
    --batch "${BATCH:-256}" \
    --workers 6 \
    --max-steps "$STEPS" \
    --lr "$LR" \
    --td-weight "$TD_W" \
    --cql-weight "$CQL_W" \
    --anchor-weight "$ANCHOR" \
    --reward "$REWARD" \
    --save-every 2000 \
    --eval-every 1000 \
    --val-batches 16 \
    --run-name "$RUN_NAME" \
    --run-dir "$RUN_DIR" \
    2>&1 | tee "$RUN_DIR/train.log"

echo "[run_round] stage 3/4: 导出 ONNX"
python3 -m train.export_onnx \
    --ckpt "$OUT_DIR/final.pt" \
    --out "$OUT_DIR/student.onnx"

echo "[run_round] stage 4/4: 1v3 ${EVAL_GAMES} 局（对手 ${TEACHER}）"
python3 -m train.play_vs \
    --student "$OUT_DIR/student.onnx" \
    --teacher "$TEACHER" \
    --version "${VERSION:-3}" \
    --games "$EVAL_GAMES" \
    --log-dir "$OUT_DIR/vs" \
    2>&1 | tee "$RUN_DIR/eval.log"

python3 -m train.tracker --run-dir "$RUN_DIR" --eval-json "$OUT_DIR/vs/result.json"

echo "[run_round] done."
echo "  检查点: $OUT_DIR/final.pt"
echo "  ONNX:   $OUT_DIR/student.onnx"
echo "  复盘卡: $RUN_DIR/card.md"
