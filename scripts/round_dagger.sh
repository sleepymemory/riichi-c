#!/usr/bin/env bash
# 后台跑一轮完整 DAgger：生成 -> 合并 -> 蒸馏 -> 导出 -> 评测 -> 异质牌桌。
# 所有日志落在 build/ 与 build/rounds/<round>/，监控台（:3081）会自动读取。
set -u
cd "$(dirname "$0")/.."
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export PYTHONUNBUFFERED=1

ROUND=${ROUND:-r2}
INIT_PT=${INIT_PT:-build/distill_v4_dagger1/final.pt}
TEACHER=${TEACHER:-build/models/model_v4_20240308_best_min.pth}
# 允许绝对路径；只有相对路径才拼项目根
case "$TEACHER" in
  /*) TCH="$TEACHER" ;;
  *)  TCH="$PWD/$TEACHER" ;;
esac
GEN_GAMES=${GEN_GAMES:-4096}
GEN_PROCS=${GEN_PROCS:-12}
DISTILL_STEPS=${DISTILL_STEPS:-20000}
EVAL_GAMES=${EVAL_GAMES:-100}
OUT_PT=build/distill_${ROUND}
OUT_ONNX=build/models/student_${ROUND}.onnx
GEN_DIR=build/dagger_${ROUND}
MERGED=build/${ROUND}_merged
RUNDIR=build/rounds/${ROUND}
mkdir -p "$RUNDIR" "$GEN_DIR"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUNDIR/progress.log"; }

log "ROUND=$ROUND start  init=$INIT_PT  teacher=$TEACHER  gen=$GEN_GAMES  distill=$DISTILL_STEPS"

# 1) 生成
per=$((GEN_GAMES / GEN_PROCS))
log "stage=gen procs=$GEN_PROCS per=$per"
pids=()
for i in $(seq 1 "$GEN_PROCS"); do
  mkdir -p "$GEN_DIR/s$i"
  python3 -m train.rl.gen --model "$INIT_PT" --out "$GEN_DIR/s$i" --games "$per" \
      --n-games 128 --version 4 --gzip-level 1 --seed $((7000 + i)) \
      > "$GEN_DIR/s$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
log "stage=gen done fail=$fail"
[ "$fail" -gt 0 ] && { log "ABORT gen failures"; exit 1; }

# 2) 合并已有语料 + 新语料
log "stage=merge -> $MERGED"
rm -rf "$MERGED" && mkdir -p "$MERGED"
total=$(find build/dagger3 build/dagger_v4_1 "$GEN_DIR" -maxdepth 2 -name '*.json.gz' 2>/dev/null | wc -l)
i=0
for d in build/dagger3 build/dagger_v4_1 build/dagger_r2 "$GEN_DIR"; do
  tag=$(echo "$d" | tr '/' '_')
  for f in "$d"/*.json.gz "$d"/*/*.json.gz; do
    [ -e "$f" ] || continue
    ln -s "$(realpath "$f")" "$MERGED/${tag}_$(basename "$(dirname "$f")")_$(basename "$f")"
    i=$((i+1))
    if [ $((i % 500)) -eq 0 ]; then log "stage=merge files=$i/$total"; fi
  done
done
n=$(ls "$MERGED" | wc -l); log "stage=merge done files=$n/$total"

# 3) 蒸馏
log "stage=distill steps=$DISTILL_STEPS -> $OUT_PT (log: build/distill_${ROUND}.log)"
rm -rf "$OUT_PT"
python3 -u -m train.distill --teacher "$TEACHER" --version 4 --logs "$MERGED" \
    --init "$INIT_PT" --d 288 --layers 9 --heads 4 --ff 1152 \
    --out "$OUT_PT" --max-steps "$DISTILL_STEPS" --batch 256 --workers 8 --buffer 4096 \
    --lr 1.5e-4 > "build/distill_${ROUND}.log" 2>&1
rc=$?; log "stage=distill done rc=$rc"
[ "$rc" -ne 0 ] && exit 1

# 4) 导出
log "stage=export -> $OUT_ONNX"
python3 -m train.export_onnx --ckpt "$OUT_PT/final.pt" --out "$OUT_ONNX" 2>&1 | tail -2 >> "$RUNDIR/progress.log"

# 5) 1v3 评测
log "stage=1v3 games=$EVAL_GAMES"
rm -rf "build/vs_${ROUND}"
python3 -u -m train.play_vs --student "$OUT_ONNX" --teacher "$TCH" \
    --version 4 --games "$EVAL_GAMES" --log-dir "build/vs_${ROUND}" \
    > "build/vs_${ROUND}.log" 2>&1
log "stage=1v3 done $(tail -1 "build/vs_${ROUND}.log")"

# 6) 异质牌桌
log "stage=rh_table games=$GEN_GAMES procs=8"
AGENTS="m:$OUT_ONNX:v4,m:build/models/m20240308_best_min.onnx:v4,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth" \
GAMES=25 OUT="build/rh_table_${ROUND}" bash scripts/run_rh_table.sh > "build/rh_table_${ROUND}.log" 2>&1
log "stage=rh_table done"
log "ROUND=$ROUND ALL DONE"
