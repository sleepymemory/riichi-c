#!/usr/bin/env bash
# 解包 2009-2023 凤凰卓 tar，转成与 build/houou_logs 相同的 .json.gz 结构，并重建全量索引。
set -u
cd "$(dirname "$0")/.."
SRC=build/houou_src
TMP=build/houou_zst_rest
OUT=build/houou_logs
LOG=build/convert_rest.log
mkdir -p "$TMP" "$OUT"
exec >>"$LOG" 2>&1
ts() { date '+%F %H:%M:%S'; }
say() { echo "[$(ts)] $*"; }

say "=== convert rest start ==="
for y in $(seq 2009 2023); do
  d="$TMP/tenhou-houou-$y"
  if [ -d "$d" ]; then say "skip extract $y"; continue; fi
  say "extract $y"
  nice -n 10 tar -xf "$SRC/tenhou-houou-$y.tar" -C "$TMP" || say "extract $y failed"
done

say "convert"
find "$TMP" -name '*.zst' -print0 | nice -n 10 xargs -0 -P "${P:-12}" -I{} bash -c '
  f="$1"; b=$(basename "$f" .zst); d="${b:0:2}"
  mkdir -p "'"$OUT"'/$d"
  nice -n 10 zstd -dc "$f" | nice -n 10 gzip -1 > "'"$OUT"'/$d/$b.json.gz"
' _ {}

say "index"
find "$OUT" -name '*.json.gz' | sort > build/houou_index_full.txt
say "files=$(wc -l < build/houou_index_full.txt)"
say "=== convert rest done ==="
