import os, sys, numpy as np
sys.path.insert(0, os.getcwd())
from train.bc import replay_bc

files = [ln.strip() for ln in open("build/bc_train/train.txt")]
import random
random.seed(0)
sample = random.sample(files, 400)
mx, nan, inf, n = 0.0, 0, 0, 0
worst = None
for p in sample:
    try:
        for s in replay_bc(p, 3):
            o = s["obs"]
            m = float(np.abs(o).max())
            if not np.isfinite(o).all():
                nan += int(np.isnan(o).sum()); inf += int(np.isinf(o).sum())
            if m > mx:
                mx, worst = m, p
            n += 1
    except Exception as e:
        print("ERR", p, e)
print(f"games={len(sample)} samples={n} max_abs={mx:.3f} nan={nan} inf={inf} worst={worst}", flush=True)
