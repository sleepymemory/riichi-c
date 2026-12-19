#!/usr/bin/env python3
"""合并旧牌河/副露样本与 meld_extra，训练新的牌面分类器。

  python3 -m tools.advisor.ocr.train_mixed --out tools/advisor/data/ocr/tiles_v2.pt
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.advisor.ocr.labels import CLASSES
from tools.advisor.ocr.train import Net


def load(path):
    d = np.load(path)
    return d["X"], d["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="tools/advisor/data/ocr/tiles_v1.npz")
    ap.add_argument("--extra", default="tools/advisor/data/ocr/meld_extra.npz")
    ap.add_argument("--out", default="tools/advisor/data/ocr/tiles_v2.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--meld-weight", type=float, default=2.0)
    a = ap.parse_args()
    X1, y1 = load(a.base)
    X2, y2 = load(a.extra)
    print("base", X1.shape, "extra", X2.shape, flush=True)
    # 额外副露样本重复，提升占比；extra 已含 4 个旋转
    reps = max(1, int(round(a.meld_weight)))
    X = np.concatenate([X1] + [X2] * reps, 0)
    y = np.concatenate([y1] + [y2] * reps, 0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, "total", len(y), flush=True)
    net = Net(len(CLASSES)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt = torch.from_numpy(X).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
    yt = torch.from_numpy(y).to(dev)
    best = 0.0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(yt), device=dev)
        cor = tot = 0
        loss_sum = 0.0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            xb = Xt[idx]
            if random.random() < 0.8:
                ang = random.uniform(-8, 8)
                th = torch.tensor([[np.cos(np.radians(ang)), -np.sin(np.radians(ang)), 0],
                                   [np.sin(np.radians(ang)), np.cos(np.radians(ang)), 0]],
                                  dtype=torch.float32, device=dev).unsqueeze(0)
                grid = F.affine_grid(th.expand(xb.size(0), -1, -1), xb.shape, align_corners=False)
                xb = F.grid_sample(xb, grid, align_corners=False)
            if random.random() < 0.5:
                xb = xb * random.uniform(0.8, 1.15)
            if random.random() < 0.5:
                xb = xb + random.uniform(-0.12, 0.12)
            xb = xb.clamp(0, 1)
            yb = yt[idx]
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += float(loss) * len(yb)
            cor += (logits.argmax(1) == yb).sum().item(); tot += len(yb)
        sched.step()
        print(f"ep{ep+1:02d} train={cor/tot:.4f} loss={loss_sum/tot:.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
        if (ep + 1) % 5 == 0 or ep == a.epochs - 1:
            torch.save({"state": net.state_dict(), "classes": CLASSES, "epoch": ep + 1}, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
