#!/usr/bin/env bash
# 分批生成 DAgger 语料（每批独立进程，避免单进程跑太久被意外杀掉）。
set -u
cd "$(dirname "$0")/.."
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export PYTHONUNBUFFERED=1
CKPT=${CKPT:-build/distill_v4_best/final.pt}
BASE=${BASE:-build/dagger_v4_1}
BATCHES=${BATCHES:-4}
PER=${PER:-256}
CONC=${CONC:-64}
mkdir -p "$BASE"
for s in $(seq 1 "$BATCHES"); do
  out="$BASE/s$s"
  mkdir -p "$out"
  echo "[batch $s] -> $out"
  python3 -m train.rl.gen --model "$CKPT" --out "$out" --games "$PER" \
      --n-games "$CONC" --version 4 --gzip-level 1 --seed $((s * 1000)) \
      >> "$BASE/batch$s.log" 2>&1 || echo "[batch $s] FAILED rc=$?"
done
echo done > "$BASE/DONE"
