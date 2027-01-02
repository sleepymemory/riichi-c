#!/usr/bin/env bash
# Generate 4x MIAI (Mikiri 4p-2613, bot B) self-play mjai logs for teacher-state
# distillation. Output layout matches build/rh_miai_1000:
#   $OUT/p{i}/0000.jsonl ... + summary.json per shard
#
# Usage (long runs: detached, log to build/research/miai_selfplay_gen.log):
#   cd <worktree>   # build/ must point at the shared build/ directory
#   GAMES=1000 SHARDS=8 SEED_BASE=10000 OUT=build/rh_miai_selfplay1000 \
#     nohup setsid bash scripts/gen_miai_selfplay.sh \
#     >> build/research/miai_selfplay_gen.log 2>&1 &
#
# Env knobs:
#   GAMES (1000) SHARDS (8) SEED_BASE (10000) OUT (build/rh_miai_selfplay1000)
#   WEIGHTS (build/miai/riichi-4p-2613.safetensors) BOT (B)
#   NICE_LEVEL (10) OMP_NUM_THREADS (2)
#   LOG (build/research/miai_selfplay_gen.log) for the plan header
#   DONE (build/research/<dataset>.DONE) FAILED (build/research/<dataset>.FAILED)
#   DRY_RUN (0) - print the per-shard plan and exit without launching anything
#
# Shards are seeded SEED_BASE + i and get floor/ceil(GAMES/SHARDS) games each.
# Each shard is one `tools/rh_table.py` process with 4x MIAI B seats, nice 10.
# Per-shard stdout/stderr -> $OUT/p{i}.log ; pids -> $OUT/pids.txt.
# The completion marker is written only when every shard produced its target
# number of .jsonl files. A failed shard writes <dataset>.FAILED instead.
set -u
cd "$(dirname "$0")/.." || exit 1

case "${1:-}" in
  -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
esac

PY=${PY:-$HOME/.venvs/riichienv/bin/python}
GAMES=${GAMES:-1000}
SHARDS=${SHARDS:-8}
SEED_BASE=${SEED_BASE:-10000}
OUT=${OUT:-build/rh_miai_selfplay1000}
WEIGHTS=${WEIGHTS:-build/miai/riichi-4p-2613.safetensors}
BOT=${BOT:-B}
NICE_LEVEL=${NICE_LEVEL:-10}
DRY_RUN=${DRY_RUN:-0}
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

case "$OUT" in
  /*) ;;
  *) OUT="$PWD/$OUT" ;;
esac
NAME=$(basename "$OUT")
DATASET=${DATASET:-${NAME#rh_}}
LOG=${LOG:-build/research/miai_selfplay_gen.log}
DONE=${DONE:-build/research/${DATASET}.DONE}
FAILED=${FAILED:-build/research/${DATASET}.FAILED}

AGENTS="x:${WEIGHTS}:${BOT},x:${WEIGHTS}:${BOT},x:${WEIGHTS}:${BOT},x:${WEIGHTS}:${BOT}"

if [ "$SHARDS" -lt 1 ] || [ "$GAMES" -lt 1 ]; then
  echo "[gen] invalid GAMES=$GAMES SHARDS=$SHARDS" >&2
  exit 2
fi
if [ ! -f "$WEIGHTS" ]; then
  echo "[gen] missing weights: $WEIGHTS" >&2
  exit 2
fi

base=$((GAMES / SHARDS))
rem=$((GAMES % SHARDS))

shard_games() {  # $1 = shard index -> target games for that shard
  local extra=0
  if [ "$1" -lt "$rem" ]; then extra=1; fi
  echo $((base + extra))
}

if [ "$DRY_RUN" = "1" ]; then
  echo "[gen] DRY_RUN out=$OUT games=$GAMES shards=$SHARDS seed_base=$SEED_BASE"
  echo "[gen] agents=$AGENTS"
  for ((i = 0; i < SHARDS; i++)); do
    echo "[gen] plan p$i games=$(shard_games "$i") seed=$((SEED_BASE + i))"
  done
  echo "[gen] done=$DONE log=$LOG"
  exit 0
fi

mkdir -p "$OUT" "$(dirname "$LOG")" "$(dirname "$DONE")" "$(dirname "$FAILED")" || exit 2
exec 9>"$OUT/.gen.lock"
if ! flock -n 9; then
  echo "[gen] another generator holds $OUT/.gen.lock; refusing to start"
  exit 0
fi
rm -f "$DONE" "$FAILED" "$OUT/pids.txt"

{
  echo "[gen] START $(date -Is) host=$(hostname) games=$GAMES shards=$SHARDS seed_base=$SEED_BASE"
  echo "[gen] out=$OUT weights=$WEIGHTS bot=$BOT nice=$NICE_LEVEL OMP=$OMP_NUM_THREADS"
} > "$OUT/manifest.txt"

declare -a pids=()
for ((i = 0; i < SHARDS; i++)); do
  n=$(shard_games "$i")
  seed=$((SEED_BASE + i))
  if [ "$n" -le 0 ]; then continue; fi
  sd="$OUT/p$i"
  have=$(find "$sd" -maxdepth 1 -name '*.jsonl' 2>/dev/null | wc -l | tr -d ' ')
  if [ "$have" -ge "$n" ]; then
    echo "[gen] skip p$i already $have/$n"
    continue
  fi
  mkdir -p "$sd"
  echo "[gen] start p$i games=$n seed=$seed $(date -Is)"
  nice -n "$NICE_LEVEL" "$PY" -u tools/rh_table.py \
      --agents "$AGENTS" --games "$n" --seed "$seed" --out "$sd" \
      >> "$OUT/p$i.log" 2>&1 &
  pids[$i]=$!
  echo "$i $n $seed ${pids[$i]}" >> "$OUT/pids.txt"
done

fail=0
for ((i = 0; i < SHARDS; i++)); do
  pid=${pids[$i]:-}
  if [ -z "$pid" ]; then continue; fi
  wait "$pid"
  rc=$?
  n=$(shard_games "$i")
  have=$(find "$OUT/p$i" -maxdepth 1 -name '*.jsonl' 2>/dev/null | wc -l | tr -d ' ')
  if [ "$rc" -ne 0 ] || [ "$have" -lt "$n" ]; then
    echo "[gen] FAIL p$i rc=$rc jsonl=$have/$n $(date -Is)"
    fail=$((fail + 1))
  else
    echo "[gen] done p$i rc=$rc jsonl=$have/$n $(date -Is)"
  fi
done

total=$(find "$OUT" -maxdepth 2 -name '*.jsonl' 2>/dev/null | wc -l | tr -d ' ')
echo "[gen] END $(date -Is) total_jsonl=$total expected=$GAMES fail=$fail" >> "$OUT/manifest.txt"
if [ "$fail" -eq 0 ] && [ "$total" -ge "$GAMES" ]; then
  echo "[gen] DONE total_jsonl=$total $(date -Is)"
  touch "$DONE"
else
  echo "[gen] FAILED total_jsonl=$total fail=$fail $(date -Is)"
  echo "fail=$fail total=$total expected=$GAMES" > "$FAILED"
  exit 1
fi
