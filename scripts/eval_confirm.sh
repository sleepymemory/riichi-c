#!/usr/bin/env bash
# 独立种子复测：同 eval_arm.sh，但种子基准可调，用于扩大样本量。
# 用法: bash scripts/eval_confirm.sh <name> <onnx> <games> <procs> <seed_base>
set -euo pipefail
cd "$(dirname "$0")/.."
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
NAME=$1
ONNX=$2
GAMES=${3:-4000}
PROCS=${4:-8}
BASE=${5:-9000}
TEACHER=${TEACHER:-build/models/mortal_v3.pth}
DEVICE=${DEVICE:-cuda}
OUT=build/arm_eval/${NAME}_c2
rm -rf "$OUT"
mkdir -p "$OUT"
PER=$(( (GAMES + PROCS - 1) / PROCS ))
pids=()
for p in $(seq 0 $((PROCS - 1))); do
  python3 -m train.play_vs --student "$ONNX" --teacher "$TEACHER" --version 3 \
    --games "$PER" --seed $((BASE + p * 1000)) --device "$DEVICE" \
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
