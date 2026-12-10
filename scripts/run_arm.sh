#!/usr/bin/env bash
# 单臂实验：从 BC 终点 last.pt 再训，默认 300k 步，导出、评测。
# 可用环境变量覆盖：GAMES / TOTAL / STOP / LR / MINLR
# 用法: bash scripts/run_arm.sh <name> [额外 bc 参数...]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1
shift
OUT=build/arm_$NAME
GAMES=${GAMES:-375509}
TOTAL=${TOTAL:-2200000}
STOP=${STOP:-$TOTAL}
LR=${LR:-1e-4}
MINLR=${MINLR:-5e-5}
rm -rf "$OUT"
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
echo "[arm $NAME] start $(date +%F' '%T)"
python3 -m train.bc --index build/houou_index.txt --out "$OUT" \
  --games "$GAMES" --val-games 3000 --test-games 3000 --version 3 \
  --d 288 --layers 9 --heads 4 --ff 1152 --batch 128 \
  --lr "$LR" --min-lr "$MINLR" --warmup 0 --total-steps "$TOTAL" --stop-step "$STOP" \
  --cycle-hours 99 --snapshot-min 15 --val-batches 20 --compile \
  --label-smoothing 0.05 --gn-skip 5 --cool-loss 2.5 --workers 8 --seed 1234 \
  --resume build/bc_9m/last.pt "$@"
if [ ! -f "$OUT/last.pt" ]; then echo "[arm $NAME] no checkpoint"; exit 1; fi
python3 -m train.export_onnx --ckpt "$OUT/last.pt" --out "build/models/arm_$NAME.onnx"
bash scripts/eval_arm.sh "$NAME" "build/models/arm_$NAME.onnx" 1500 8
echo "[arm $NAME] done $(date +%F' '%T)" | tee -a build/arms_report.txt
