#!/usr/bin/env bash
# 后台补齐 2009-2023 凤凰卓原始 tar（只下载，不转换；转换放白天，避免抢 CPU）。
set -u
cd "$(dirname "$0")/.."
SRC=build/houou_src
mkdir -p "$SRC"
BASE=https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai/resolve/main
LOG=build/fetch_houou_rest.log
for y in $(seq 2009 2023); do
  f=tenhou-houou-$y.tar
  if [ -s "$SRC/$f.done" ]; then echo "[skip] $f" >>"$LOG"; continue; fi
  echo "[start] $f $(date '+%H:%M:%S')" >>"$LOG"
  curl -L --retry 3 --retry-delay 5 -C - -m 5400 -o "$SRC/$f" "$BASE/$f" >>"$LOG" 2>&1
  if [ -s "$SRC/$f" ]; then touch "$SRC/$f.done"; fi
  echo "[end] $f $(date '+%H:%M:%S') $(du -h "$SRC/$f" | cut -f1)" >>"$LOG"
done
echo "[all done] $(date '+%F %T')" >>"$LOG"
