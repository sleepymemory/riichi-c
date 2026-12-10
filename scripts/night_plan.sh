#!/usr/bin/env bash
# 夜间无人值守流水线：
#   23:20 当前 BC 结束 → 导出/1v3/牌桌 → 依 val 曲线决定：
#     A. val 仍在涨：resume 0.5 epoch（+~2.6h）
#     B. val 平台：9.4M 模型从零训练（1 个 epoch 的 ~86%）
#   → 再导出 + 1v3 + 牌桌 → 写 build/night_report.md
set -u
cd "$(dirname "$0")/.."
LOG=build/night_plan.log
exec >>"$LOG" 2>&1
ts() { date '+%m-%d %H:%M:%S'; }
say() { echo "[$(ts)] $*"; }
stage() { echo "$*" > build/night_stage.txt; say "STAGE: $*"; }

export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
PY=python3
OUT_A=build/bc_houou

say "=== night plan start ==="

# 1) 等当前 BC 结束（最多 4h）
for i in $(seq 1 240); do
  pgrep -f 'python3 -m train\.bc' >/dev/null || break
  sleep 60
done
say "bc_houou finished"

# 2) 导出 + 评估 A
$PY -m train.export_onnx --ckpt $OUT_A/last.pt --out build/models/bc_houou.onnx \
  > build/night_export_a.log 2>&1 || say "export A failed"
stage "eval-a"
$PY -m train.play_vs --student build/models/bc_houou.onnx --teacher build/models/mortal_v3.pth \
  --version 3 --games 500 --log-dir build/vs_houou500 > build/night_vs_a.log 2>&1 || say "1v3 A failed"
OUT=build/rh_table_houou \
  AGENTS="m:build/models/bc_houou.onnx:v3,m:build/models/student_v4.onnx:v3,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth" \
  GAMES=25 bash scripts/run_rh_table.sh > build/night_table_a.log 2>&1 || say "table A failed"

# 3) 依据 val 决定下一步
DEC=$($PY - <<'PY'
import json
rows=[json.loads(l) for l in open('build/bc_houou/val.jsonl') if l.strip()]
if len(rows)>=2:
    d=rows[-1]['val_acc']-rows[-2]['val_acc']
else:
    d=0.0
print(('resume' if d>0.0015 else '9m'), d, rows[-1]['val_acc'] if rows else 0)
PY
)
say "decision: $DEC"
MODE=$(echo "$DEC" | cut -d' ' -f1)

if [ "$MODE" = "resume" ]; then
  stage "train-resume"
  $PY -m train.bc --index build/houou_index.txt --out build/bc_houou_more --games 375509 \
    --val-games 3000 --test-games 3000 --version 3 --d 256 --layers 8 --heads 4 --ff 1024 \
    --batch 128 --lr 1.5e-4 --warmup 0 --total-steps 2775000 --stop-step 2775000 \
    --cycle-hours 2 --snapshot-min 5 --val-batches 40 --compile --label-smoothing 0.05 \
    --gn-skip 5 --cool-loss 2.5 --workers 8 --resume $OUT_A/last.pt \
    > build/bc_houou_more.log 2>&1
  FINAL=build/bc_houou_more
else
  stage "train-9m"
  $PY -m train.bc --index build/houou_index.txt --out build/bc_9m --games 375509 \
    --val-games 3000 --test-games 3000 --version 3 --d 288 --layers 9 --heads 4 --ff 1152 \
    --batch 128 --lr 3e-4 --warmup 2000 --total-steps 1600000 --cycle-hours 2 --snapshot-min 5 \
    --val-batches 40 --compile --label-smoothing 0.05 --gn-skip 5 --cool-loss 2.5 \
    --workers 8 --seed 1234 > build/bc_9m.log 2>&1
  FINAL=build/bc_9m
fi
say "phase2 done: $FINAL"

# 4) 评估 B
stage "eval-b"
$PY -m train.export_onnx --ckpt $FINAL/last.pt --out build/models/night_final.onnx \
  > build/night_export_b.log 2>&1 || say "export B failed"
$PY -m train.play_vs --student build/models/night_final.onnx --teacher build/models/mortal_v3.pth \
  --version 3 --games 500 --log-dir build/vs_night500 > build/night_vs_b.log 2>&1 || say "1v3 B failed"
OUT=build/rh_table_night \
  AGENTS="m:build/models/night_final.onnx:v3,m:build/models/student_v4.onnx:v3,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth" \
  GAMES=25 bash scripts/run_rh_table.sh > build/night_table_b.log 2>&1 || say "table B failed"

# 5) 汇总
$PY - <<'PY' > build/night_report.md 2>&1
import json, glob, os
def rows(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
print("# 夜间流水线报告\n")
for name, d in [("A: bc_houou (6.72M)", "build/bc_houou"), ("B: final", "build/bc_9m" if os.path.exists("build/bc_9m") else "build/bc_houou_more")]:
    sp = os.path.join(d, "split.json")
    if not os.path.exists(sp):
        continue
    ev = rows(os.path.join(d, "val.jsonl"))
    print(f"## {name}")
    print("- val:", [(e["step"], round(e["val_acc"]*100,2)) for e in ev])
    print()
def show_vs(p, label):
    p = os.path.join(p, "result.json")
    if not os.path.exists(p): return
    r = json.load(open(p))
    print(f"## 1v3 {label}: avg_rank={r.get('avg_rank')} avg_pt={r.get('avg_pt')} rankings={r.get('rankings')}\n")
show_vs("build/vs_houou500", "A vs teacher")
show_vs("build/vs_night500", "B vs teacher")
print("## stage\n" + open("build/night_stage.txt").read() if os.path.exists("build/night_stage.txt") else "")
PY
stage "done"
say "=== night plan done ==="
