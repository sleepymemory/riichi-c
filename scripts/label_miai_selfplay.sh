#!/usr/bin/env bash
# Label MIAI self-play logs with the MIAI (Mikiri 2613) GPU teacher.
#
# Waits for the generation DONE marker, checks free GPU memory, then labels one
# shard directory at a time so the output layout matches build/miai_labels_gpu:
#   $LOGS/p0/*.jsonl  ->  $OUT/p0/0000.npz ...
# (tools/miai_label_gpu.py names outputs relative to a single input directory,
# so passing the whole tree at once would flatten p0/0000 -> p0__0000.npz.)
#
# Usage (long runs: detached, log to build/research/miai_selfplay_label.log):
#   cd <worktree>
#   nohup setsid bash scripts/label_miai_selfplay.sh \
#     >> build/research/miai_selfplay_label.log 2>&1 &
#
# Env knobs:
#   LOGS (build/rh_miai_selfplay1000) OUT (build/miai_labels_selfplay1000)
#   WAIT_DONE (build/research/<dataset>.DONE)
#   LABELED_DONE (build/research/miai_selfplay_labeled.DONE)
#   FAILED (build/research/miai_selfplay_label.FAILED)
#   WORKERS (2) COMPUTE (fp32) CHUNK (1024) NICE_LEVEL (10)
#   MIN_FREE_MB (2000) GPU_WAIT_MAX (7200 seconds)
#   WAIT_GEN_TIMEOUT (0 = wait forever) WAIT_POLL (30 seconds)
#   DRY_RUN (0) - wait for DONE, print the plan, never touch the GPU
#
# The labeler skips .npz files that already exist, so reruns are resumable.
# The labeled marker is written only when every log has a matching npz.
set -u
cd "$(dirname "$0")/.." || exit 1

case "${1:-}" in
  -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
esac

PY=${PY:-$HOME/.venvs/riichienv/bin/python}
LOGS=${LOGS:-build/rh_miai_selfplay1000}
OUT=${OUT:-build/miai_labels_selfplay1000}
NAME=$(basename "$LOGS")
DATASET=${DATASET:-${NAME#rh_}}
WAIT_DONE=${WAIT_DONE:-build/research/${DATASET}.DONE}
LABELED_DONE=${LABELED_DONE:-build/research/miai_selfplay_labeled.DONE}
FAILED=${FAILED:-build/research/miai_selfplay_label.FAILED}
LOG=${LOG:-build/research/miai_selfplay_label.log}
WORKERS=${WORKERS:-2}
COMPUTE=${COMPUTE:-fp32}
CHUNK=${CHUNK:-1024}
NICE_LEVEL=${NICE_LEVEL:-10}
MIN_FREE_MB=${MIN_FREE_MB:-2000}
GPU_WAIT_MAX=${GPU_WAIT_MAX:-7200}
WAIT_GEN_TIMEOUT=${WAIT_GEN_TIMEOUT:-0}
WAIT_POLL=${WAIT_POLL:-30}
DRY_RUN=${DRY_RUN:-0}
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

log() { echo "[label] $* $(date -Is)"; }

shards=()
for d in "$LOGS"/p*; do
  [ -d "$d" ] || continue
  if find "$d" -maxdepth 1 -name '*.jsonl' 2>/dev/null | head -1 | grep -q .; then
    shards+=("$(basename "$d")")
  fi
done
if [ "${#shards[@]}" -eq 0 ]; then
  log "no shard dirs with *.jsonl under $LOGS"
  exit 2
fi

if [ ! -f "$WAIT_DONE" ]; then
  waited=0
  while [ ! -f "$WAIT_DONE" ]; do
    if [ "$WAIT_GEN_TIMEOUT" -gt 0 ] && [ "$waited" -ge "$WAIT_GEN_TIMEOUT" ]; then
      log "generation not done after ${waited}s (missing $WAIT_DONE); aborting"
      exit 4
    fi
    if [ $((waited % 300)) -lt "$WAIT_POLL" ]; then
      log "waiting for $WAIT_DONE (${waited}s)"
    fi
    sleep "$WAIT_POLL"
    waited=$((waited + WAIT_POLL))
  done
fi
log "generation DONE: $WAIT_DONE"

gpu_free_mb() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
      | head -1 | tr -dc '0-9'
  else
    # nvidia-smi may be absent in slim containers; ask torch instead.
    "$PY" - <<'PY' 2>/dev/null
import torch
if torch.cuda.is_available():
    free, _total = torch.cuda.mem_get_info()
    print(int(free // (1024 * 1024)))
else:
    print(-1)
PY
  fi
}

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN logs=$LOGS out=$OUT workers=$WORKERS compute=$COMPUTE"
  for sh in "${shards[@]}"; do
    nlogs=$(find "$LOGS/$sh" -maxdepth 1 -name '*.jsonl' | wc -l | tr -d ' ')
    nlab=$(find "$OUT/$sh" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')
    log "DRY_RUN would label $sh logs=$nlogs existing=$nlab -> $OUT/$sh"
  done
  exit 0
fi

rm -f "$LABELED_DONE" "$FAILED"
waited=0
while :; do
  free=$(gpu_free_mb)
  if [ -z "$free" ]; then free=-1; fi
  if [ "$free" -ge "$MIN_FREE_MB" ]; then
    log "GPU free=${free}MB >= ${MIN_FREE_MB}MB"
    break
  fi
  if [ "$waited" -ge "$GPU_WAIT_MAX" ]; then
    log "GPU still busy (free=${free}MB < ${MIN_FREE_MB}MB) after ${waited}s; aborting"
    echo "gpu_busy free=${free}MB after=${waited}s" > "$FAILED"
    exit 3
  fi
  log "GPU busy (free=${free}MB < ${MIN_FREE_MB}MB), waiting ${WAIT_POLL}s"
  sleep "$WAIT_POLL"
  waited=$((waited + WAIT_POLL))
done

mkdir -p "$OUT" "$(dirname "$LABELED_DONE")" "$(dirname "$FAILED")" || exit 2

fail=0
for sh in "${shards[@]}"; do
  nlogs=$(find "$LOGS/$sh" -maxdepth 1 -name '*.jsonl' | wc -l | tr -d ' ')
  nlab=$(find "$OUT/$sh" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')
  if [ "$nlogs" -gt 0 ] && [ "$nlab" -ge "$nlogs" ]; then
    log "$sh already labeled $nlab/$nlogs; skip"
    continue
  fi
  mkdir -p "$OUT/$sh"
  log "label $sh logs=$nlogs existing=$nlab workers=$WORKERS compute=$COMPUTE"
  t0=$(date +%s)
  nice -n "$NICE_LEVEL" "$PY" -u tools/miai_label_gpu.py "$LOGS/$sh" \
      --out "$OUT/$sh" --workers "$WORKERS" --compute "$COMPUTE" --chunk "$CHUNK" \
      >> "$LOG" 2>&1
  rc=$?
  nlab=$(find "$OUT/$sh" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')
  log "done $sh rc=$rc npz=$nlab/$nlogs secs=$(( $(date +%s) - t0 ))"
  if [ "$rc" -ne 0 ] || [ "$nlab" -lt "$nlogs" ]; then
    fail=$((fail + 1))
  fi
done

"$PY" - "$LOGS" "$OUT" <<'PY'
import datetime
import json
import os
import sys

logs_root, out_root = sys.argv[1], sys.argv[2]
shards = {}
tot_logs = tot_labels = 0
for sh in sorted(os.listdir(logs_root)):
    sd = os.path.join(logs_root, sh)
    if not os.path.isdir(sd):
        continue
    logs = {f[:-6] for f in os.listdir(sd) if f.endswith(".jsonl")}
    if not logs:
        continue
    ld = os.path.join(out_root, sh)
    labels = {f[:-4] for f in os.listdir(ld) if f.endswith(".npz")} if os.path.isdir(ld) else set()
    shards[sh] = {
        "logs": len(logs),
        "labels": len(labels),
        "missing_labels": sorted(logs - labels),
        "unpaired_labels": sorted(labels - logs),
    }
    tot_logs += len(logs)
    tot_labels += len(labels)
manifest = {
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "logs": os.path.abspath(logs_root),
    "labels_root": os.path.abspath(out_root),
    "totals": {
        "logs": tot_logs,
        "labels": tot_labels,
        "missing_labels": sum(len(v["missing_labels"]) for v in shards.values()),
        "unpaired_labels": sum(len(v["unpaired_labels"]) for v in shards.values()),
    },
    "shards": shards,
}
os.makedirs(out_root, exist_ok=True)
with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
print(json.dumps(manifest["totals"], ensure_ascii=False))
ok = manifest["totals"]["missing_labels"] == 0 and manifest["totals"]["unpaired_labels"] == 0
sys.exit(0 if ok else 1)
PY
mrc=$?

if [ "$fail" -eq 0 ] && [ "$mrc" -eq 0 ]; then
  log "LABELED DONE logs=$LOGS out=$OUT"
  touch "$LABELED_DONE"
else
  log "LABEL FAILED fail_shards=$fail manifest_rc=$mrc"
  echo "fail_shards=$fail manifest_rc=$mrc" > "$FAILED"
  exit 1
fi
