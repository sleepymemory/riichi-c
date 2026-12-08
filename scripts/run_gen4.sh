#!/usr/bin/env bash
# 4 个并行的 v4 DAgger 生成进程，每个 256 局，互不干扰。
set -u
cd "$(dirname "$0")/.."
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export PYTHONUNBUFFERED=1
CKPT=${CKPT:-build/distill_v4_best/final.pt}
BASE=${BASE:-build/dagger_v4_1}
PER=${PER:-256}
CONC=${CONC:-64}
mkdir -p "$BASE"
pids=()
for s in 1 2 3 4; do
  mkdir -p "$BASE/s$s"
  python3 -m train.rl.gen --model "$CKPT" --out "$BASE/s$s" --games "$PER" \
      --n-games "$CONC" --version 4 --gzip-level 1 --seed $((s * 1000)) \
      > "$BASE/s$s.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "done fail=$fail" > "$BASE/DONE"
