#!/usr/bin/env bash
# 统一评测：N 局 1v3、8 进程、固定老师(v3)、聚合 ranked 统计。
# 用法: bash scripts/eval_arm.sh <name> <onnx> [games] [procs]
set -euo pipefail
cd "$(dirname "$0")/.."
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
NAME=$1
ONNX=$2
GAMES=${3:-3000}
PROCS=${4:-8}
TEACHER=${TEACHER:-build/models/mortal_v3.pth}
DEVICE=${DEVICE:-cuda}
OUT=build/arm_eval/$NAME
rm -rf "$OUT"
mkdir -p "$OUT"
PER=$(( (GAMES + PROCS - 1) / PROCS ))
pids=()
for p in $(seq 0 $((PROCS - 1))); do
  python3 -m train.play_vs --student "$ONNX" --teacher "$TEACHER" --version 3 \
    --games "$PER" --seed $((20000 + p * 1000)) --device "$DEVICE" \
    --log-dir "$OUT/p$p" > "$OUT/p$p.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || echo "worker $pid failed"; done
python3 - "$OUT" "$NAME" <<'PY'
import glob, json, sys
out, name = sys.argv[1], sys.argv[2]
rk = [0, 0, 0, 0]
games = 0
for f in sorted(glob.glob(out + "/p*/result.json")):
    d = json.load(open(f))
    rk = [a + b for a, b in zip(rk, d["rankings"])]
    games += int(d["games"])
tot = sum(rk)
ar = sum((i + 1) * v for i, v in enumerate(rk)) / tot
pt = (rk[0] * 90 + rk[1] * 45 + rk[3] * (-135)) / tot
json.dump({"name": name, "rankings": rk, "avg_rank": ar, "avg_pt": pt,
           "games": games, "counted": tot}, open(out + "/result.json", "w"), indent=2)
print(f"[{name}] requested={games} counted={tot} avg_rank={ar:.3f} avg_pt={pt:.1f} rankings={rk}")
PY
