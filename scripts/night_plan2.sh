#!/usr/bin/env bash
# 夜间无人值守流水线 v2：
#   等 BC 结束 → 导出/1v3/牌桌 → 按 val 决定：
#     A. val 仍涨 → resume 0.5 epoch（到 2.775M 步）
#     B. val 平台 → 9.4M 从零训 1.6M 步
#   评估 phase2 → 若是 A，再把剩余夜晚跑一个 9.4M（"bonus"）→ 评估 → 报告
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
TABLE_AG="m:%s:v3,m:build/models/student_v4.onnx:v3,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth"

say "=== night plan v2 start ==="

for i in $(seq 1 240); do
  pgrep -f 'python3 -m train\.bc' >/dev/null || break
  sleep 60
done
say "bc_houou finished"

stage "eval-a"
$PY -m train.export_onnx --ckpt $OUT_A/last.pt --out build/models/bc_houou.onnx \
  > build/night_export_a.log 2>&1 || say "export A failed"
$PY -m train.play_vs --student build/models/bc_houou.onnx --teacher build/models/mortal_v3.pth \
  --version 3 --games 500 --log-dir build/vs_houou500 > build/night_vs_a.log 2>&1 || say "1v3 A failed"
OUT=build/rh_table_houou AGENTS="$(printf "$TABLE_AG" build/models/bc_houou.onnx)" GAMES=25 \
  bash scripts/run_rh_table.sh > build/night_table_a.log 2>&1 || say "table A failed"

DEC=$($PY - <<'PY'
import json
rows=[json.loads(l) for l in open('build/bc_houou/val.jsonl') if l.strip()]
d=(rows[-1]['val_acc']-rows[-2]['val_acc']) if len(rows)>=2 else 0.0
print(('resume' if d>0.0015 else '9m'), round(d,4), rows[-1]['val_acc'] if rows else 0)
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

stage "eval-b"
$PY -m train.export_onnx --ckpt $FINAL/last.pt --out build/models/night_final.onnx \
  > build/night_export_b.log 2>&1 || say "export B failed"
$PY -m train.play_vs --student build/models/night_final.onnx --teacher build/models/mortal_v3.pth \
  --version 3 --games 500 --log-dir build/vs_night500 > build/night_vs_b.log 2>&1 || say "1v3 B failed"
OUT=build/rh_table_night AGENTS="$(printf "$TABLE_AG" build/models/night_final.onnx)" GAMES=25 \
  bash scripts/run_rh_table.sh > build/night_table_b.log 2>&1 || say "table B failed"

# bonus：A 分支时，剩余夜晚再跑一个 9.4M（到 07:20）
if [ "$MODE" = "resume" ]; then
  TARGET=$(( $(date -d '07:20' +%s) ))
  [ $TARGET -le $(date +%s) ] && TARGET=$(( $(date -d 'tomorrow 07:20' +%s) ))
  SECS=$(( TARGET - $(date +%s) - 600 ))
  if [ $SECS -gt 10800 ]; then
    STEPS=$(( SECS * 70 ))
    [ $STEPS -gt 1300000 ] && STEPS=1300000
    [ $STEPS -lt 600000 ] && STEPS=600000
    say "bonus 9m: ${SECS}s -> ${STEPS} steps"
    stage "bonus-9m"
    $PY -m train.bc --index build/houou_index.txt --out build/bc_9m_bonus --games 375509 \
      --val-games 3000 --test-games 3000 --version 3 --d 288 --layers 9 --heads 4 --ff 1152 \
      --batch 128 --lr 3e-4 --warmup 2000 --total-steps $STEPS --cycle-hours 2 --snapshot-min 5 \
      --val-batches 40 --compile --label-smoothing 0.05 --gn-skip 5 --cool-loss 2.5 \
      --workers 8 --seed 4321 > build/bc_9m_bonus.log 2>&1
    FINAL2=build/bc_9m_bonus
    stage "eval-c"
    $PY -m train.export_onnx --ckpt $FINAL2/last.pt --out build/models/night_bonus.onnx \
      > build/night_export_c.log 2>&1 || say "export C failed"
    $PY -m train.play_vs --student build/models/night_bonus.onnx --teacher build/models/mortal_v3.pth \
      --version 3 --games 300 --log-dir build/vs_night_bonus > build/night_vs_c.log 2>&1 || say "1v3 C failed"
    OUT=build/rh_table_bonus AGENTS="$(printf "$TABLE_AG" build/models/night_bonus.onnx)" GAMES=25 \
      bash scripts/run_rh_table.sh > build/night_table_c.log 2>&1 || say "table C failed"
  fi
fi

stage "done"
$PY - <<'PY' > build/night_report.md 2>&1
import json, os
def rows(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def vs(p, label):
    f=os.path.join(p,"result.json")
    if not os.path.exists(f):
        print(f"- {label}: 无结果\n"); return
    r=json.load(open(f))
    print(f"- {label}: avg_rank={r.get('avg_rank')} avg_pt={r.get('avg_pt')} rankings={r.get('rankings')}")
def table(d, label):
    print(f"\n### 牌桌 {label}")
    for i in range(1,9):
        f=os.path.join(d,f"p{i}","result.json")
        if not os.path.exists(f): continue
        r=json.load(open(f)) if False else None
    print("（各进程明细在 build/%s/p*/ 与 .log）" % d)
print("# 夜间流水线报告\n")
for name,d in [("A: bc_houou 6.72M","build/bc_houou"),("B: phase2","build/bc_houou_more"),("B': 9M","build/bc_9m"),("C: bonus 9M","build/bc_9m_bonus")]:
    if not os.path.exists(d): continue
    print(f"## {name}  `{d}`")
    for e in rows(os.path.join(d,"val.jsonl")):
        print(f"- step {e['step']}: val_acc {e['val_acc']*100:.2f}% val_loss {e['val_loss']:.4f}")
    print()
print("## 1v3 vs teacher")
vs("build/vs_houou500","A"); vs("build/vs_night500","B"); vs("build/vs_night_bonus","C")
print("\n## 牌桌目录\n- A: build/rh_table_houou\n- B: build/rh_table_night")
PY
say "=== night plan v2 done ==="
