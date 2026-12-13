#!/usr/bin/env bash
# 训练 v5：主模型（held-out f5f57da3）+ 其余 4 局 leave-one-game-out，用于报每局 held-out。
set -u
cd /home/process/dsh_Workspace/projects/game/mortal-c
export PYTHONPATH=.
D=tools/advisor/data/ocr/hand_v5.npz
for g in f5f57da3 719a4307 045fe5c9 d0810840 ae5779f9; do
  if [ "$g" = f5f57da3 ]; then OUT=tools/advisor/data/ocr/hand_cnn_v5.pt; else OUT=tools/advisor/data/ocr/hand_cnn_v5_logo_$g.pt; fi
  LOG=tools/advisor/data/ocr/train_v5_$g.log
  echo "=== $(date +%H:%M:%S) holdout=$g -> $OUT ==="
  python3 -u -m tools.advisor.ocr.train --data $D --out $OUT --epochs 300 --val-games $g > $LOG 2>&1
  echo "exit=$? holdout=$g"
  tail -n 30 $LOG
done
echo ALLDONE
