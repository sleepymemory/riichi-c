#!/usr/bin/env bash
# 500 局/模型：我们的学生 vs 3×同名 riichippo 权重，英雄座位轮换。
# 每个模型 8 个进程 × 63 局。日志在 build/tour_riichippo/。
set -u
cd "$(dirname "$0")/.."
export MORTAL_C_SO=build/librp.so
PY=~/.venvs/riichienv/bin/python
OUT=build/tour_riichippo
mkdir -p "$OUT"

models=(
  build/models/riichippo_2025.pth
  build/models/riichippo/2025-model_cql_model.pth
  build/models/riichippo/2024-model_cql_model.pth
  build/models/riichippo/2024-model_model_80.pth
  build/models/riichippo/achieve_ppo_2024_sft_2025t_kld.pth
  build/models/riichippo/achieve_ppo_2025_sft_2026t_kld.pth
)

for m in "${models[@]}"; do
  name=$(basename "$m" .pth)
  mkdir -p "$OUT/$name"
  echo "[tour] $name start $(date +%H:%M:%S)"
  for i in 0 1 2 3 4 5 6 7; do
    seed=$((2024 + i * 17))
    nohup setsid "$PY" tools/riichienv_ours.py \
      --model build/models/student_v4.onnx --version 3 \
      --games 63 --seat-cycle --seed "$seed" \
      --opp riichippo --opp-model "$m" \
      --out "$OUT/$name/part$i" > "$OUT/$name.part$i.log" 2>&1 &
  done
  wait
  echo "[tour] $name done $(date +%H:%M:%S)"
  "$PY" - "$OUT/$name" <<'PYEOF'
import json, os, sys
root = sys.argv[1]
tot = rank = score = 0
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d, "result.json")
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    tot += r["games"]
    rank += r["avg_rank"] * r["games"]
    score += r["avg_score"] * r["games"]
print(json.dumps({"dir": os.path.basename(root), "games": tot,
                  "avg_rank": round(rank / tot, 4) if tot else None,
                  "avg_score": round(score / tot, 1) if tot else None}, ensure_ascii=False))
PYEOF
done
