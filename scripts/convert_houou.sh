#!/usr/bin/env bash
# 把 houou tar 里的 .mjai.json.zst 批量转成 .json.gz（按 2 位十六进制分目录，避免单目录 80 万文件）
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=build/houou_zst
OUT=build/houou_logs
mkdir -p "$OUT"
shopt -s nullglob
files=("$SRC"/*/*.zst)
echo "files=${#files[@]}"
printf '%s\0' "${files[@]}" | xargs -0 -P "${P:-16}" -I{} bash -c '
  f="$1"; b=$(basename "$f" .zst); d="${b:0:2}"
  mkdir -p "'"$OUT"'/$d"
  zstd -dc "$f" | gzip -1 > "'"$OUT"'/$d/$b.json.gz"
' _ {}
echo "done: $(find "$OUT" -name '*.json.gz' | wc -l) files"
