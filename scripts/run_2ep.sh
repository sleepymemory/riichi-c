#!/usr/bin/env bash
# 方案 1：37.5 万局凤凰卓语料，9.4M 模型，续训到第 2 个 epoch（总 3.8M 步）。
# 自带监督：进程崩溃/epoch 耗尽后自动从 last.pt 续训，直到 stop-step 或重试上限；
# 训练结束后自动导出 ONNX、打 1v3 500 局与异质牌桌 200 局，写 build/bc_2ep_report.md。
set -u
cd "$(dirname "$0")/.." || exit 1
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export PYTHONUNBUFFERED=1

OUT=build/bc_2ep
LOG=build/bc_2ep.log
STOP=3800000
LR0=${LR0:-1e-4}          # 续训起点的基准 lr（总调度 3.8M 步）
MAX_TRIES=6

mkdir -p "$OUT" build/models
echo "[2ep] start $(date '+%F %T') stop=$STOP lr0=$LR0" >> "$LOG"

step_of() {
  python3 - "$OUT/state.json" <<'PY'
import json,sys
try:
    s=json.load(open(sys.argv[1]))
    print(int(s.get("step",0)))
except Exception:
    print(0)
PY
}

tries=0
while :; do
  step=$(step_of)
  if [ "$step" -ge "$STOP" ]; then echo "[2ep] reached stop-step $step" >> "$LOG"; break; fi

  resume=()
  if [ -f "$OUT/last.pt" ]; then resume=(--resume "$OUT/last.pt"); fi
  echo "[2ep] launch at step=$step try=$tries $(date '+%T')" >> "$LOG"
  python3 -m train.bc \
    --index build/houou_index.txt --out "$OUT" \
    --games 375509 --val-games 3000 --test-games 3000 --version 3 \
    --d 288 --layers 9 --heads 4 --ff 1152 --batch 128 \
    --lr "$LR0" --warmup 0 --total-steps "$STOP" --stop-step "$STOP" \
    --cycle-hours 2 --snapshot-min 5 --val-batches 40 --seed 1234 --workers 8 \
    --compile --label-smoothing 0.05 --gn-skip 5 --cool-loss 2.5 \
    "${resume[@]}" >> "$LOG" 2>&1
  rc=$?
  step=$(step_of)
  echo "[2ep] exit rc=$rc step=$step $(date '+%T')" >> "$LOG"
  if [ "$step" -ge "$STOP" ]; then break; fi
  tries=$((tries+1))
  if [ "$tries" -ge "$MAX_TRIES" ]; then
    echo "[2ep] STUCK after $tries retries" >> "$LOG"
    echo "STUCK step=$step tries=$tries" > build/bc_2ep_STUCK
    exit 1
  fi
  sleep 15
done

echo "[2ep] training done, start eval $(date '+%T')" >> "$LOG"

# 1) 导出 ONNX
python3 -m train.export_onnx --ckpt "$OUT/last.pt" --out build/models/bc_2ep.onnx --version 3 >> build/2ep_eval.log 2>&1

# 2) 1v3 500 局
python3 -m train.play_vs --student build/models/bc_2ep.onnx --teacher build/models/mortal_v3.pth \
  --games 500 --version 3 --log-dir build/vs_2ep >> build/2ep_eval.log 2>&1
python3 - >> build/2ep_eval.log 2>&1 <<'PY'
import json
r=json.load(open('build/vs_2ep/result.json'))
print(f"[2ep] 1v3 games={r['games']} avg_rank={r['avg_rank']:.3f} avg_pt={r['avg_pt']:.2f} rankings={r['rankings']}")
PY

# 3) 异质牌桌 200 局（8 进程 × 25）
rm -rf build/rh_table_2ep
OUT=build/rh_table_2ep \
AGENTS="m:build/models/bc_2ep.onnx:v3,m:build/models/student_v4.onnx:v3,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth" \
GAMES=25 bash scripts/run_rh_table.sh >> build/2ep_eval.log 2>&1

python3 - >> build/2ep_eval.log 2>&1 <<'PY'
import json, glob
agg={}
for f in glob.glob('build/rh_table_2ep/p*/summary.json'):
    s=json.load(open(f))
    for k,v in s['by_engine'].items():
        a=agg.setdefault(k,[0,0.0,0.0]); a[0]+=v['games']; a[1]+=v['avg_rank']*v['games']; a[2]+=v['avg_score']*v['games']
print("[2ep] rh_table:")
for k,(n,r,sc) in sorted(agg.items()): print(f"  {k:42s} {r/n:.3f} {sc/n:8.0f}")
PY

echo "[2ep] all done $(date '+%T')" >> "$LOG"
