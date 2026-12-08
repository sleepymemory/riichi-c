#!/usr/bin/env bash
# 锚定强度扫描：同一批 rl3 自对弈日志，只改 anchor/lr，各 8000 步后评测 120 局。
set -u
cd /home/process/dsh_Workspace/projects/game/mortal-c
export MORTAL_SRC=${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}
export PYTHONUNBUFFERED=1
mkdir -p build/sweep
run_one() {
  name="$1"; anchor="$2"; lr="$3"
  echo "===== [$name] anchor=$anchor lr=$lr start $(date +%H:%M:%S) ====="
  python3 -m train.rl.train_rl \
    --logs build/rl_logs/iter3 --init build/distill_big5/final.pt \
    --out "build/sweep/$name" --max-steps 8000 --batch 256 --workers 6 \
    --lr "$lr" --anchor-weight "$anchor" --td-weight 1.0 --cql-weight 0.3 \
    --reward grp --grp build/models/grp.onnx \
    --log-every 400 --save-every 8000 --val-batches 16 \
    --run-name "sweep_$name" --run-dir "runs/sweep_$name" 2>&1 | grep -E "^\[(val|step|save|done)|Traceback|Error" | tail -40
  python3 -m train.export_onnx --ckpt "build/sweep/$name/final.pt" --out "build/sweep/$name/s.onnx" 2>&1 | tail -2
  python3 -m train.play_vs --student "build/sweep/$name/s.onnx" --teacher build/models/mortal_v3.pth \
    --version 3 --games 120 --log-dir "build/sweep/$name/vs" 2>&1 | tail -3
  echo "===== [$name] done $(date +%H:%M:%S) ====="
}
run_one a1 1.0 1e-5
run_one a2 2.0 5e-6
run_one a05 0.5 3e-6
echo "ALL SWEEPS DONE $(date +%H:%M:%S)"
