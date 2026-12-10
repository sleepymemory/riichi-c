#!/usr/bin/env bash
# 2ep 训练结束后的评测链（修正 run_2ep.sh 里 export_onnx 不接受 --version 的问题）。
set -u
cd "$(dirname "$0")/.." || exit 1
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
LOG=build/2ep_eval.log
: > "$LOG"
echo "[2ep-eval] start $(date '+%F %T')" >> "$LOG"

python3 -m train.export_onnx --ckpt build/bc_2ep/last.pt --out build/models/bc_2ep.onnx >> "$LOG" 2>&1 || {
  echo "[2ep-eval] export failed" >> "$LOG"; exit 1; }
echo "[2ep-eval] export ok" >> "$LOG"

python3 -m train.play_vs --student build/models/bc_2ep.onnx --teacher build/models/mortal_v3.pth \
  --games 500 --version 3 --log-dir build/vs_2ep >> "$LOG" 2>&1
python3 - >> "$LOG" 2>&1 <<'PY'
import json
r=json.load(open('build/vs_2ep/result.json'))
print(f"[2ep-eval] 1v3 games={r['games']} avg_rank={r['avg_rank']:.3f} avg_pt={r['avg_pt']:.2f} rankings={r['rankings']}")
PY

rm -rf build/rh_table_2ep
OUT=build/rh_table_2ep \
AGENTS="m:build/models/bc_2ep.onnx:v3,m:build/models/student_v4.onnx:v3,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth" \
GAMES=25 bash scripts/run_rh_table.sh >> "$LOG" 2>&1

python3 - >> "$LOG" 2>&1 <<'PY'
import json, glob
agg={}
for f in glob.glob('build/rh_table_2ep/p*/summary.json'):
    s=json.load(open(f))
    for k,v in s['by_engine'].items():
        a=agg.setdefault(k,[0,0.0,0.0]); a[0]+=v['games']; a[1]+=v['avg_rank']*v['games']; a[2]+=v['avg_score']*v['games']
print("[2ep-eval] rh_table (200 games):")
for k,(n,r,sc) in sorted(agg.items()): print(f"  {k:42s} rank {r/n:.3f}  score {sc/n:8.0f}")
PY

echo "[2ep-eval] done $(date '+%F %T')" >> "$LOG"
