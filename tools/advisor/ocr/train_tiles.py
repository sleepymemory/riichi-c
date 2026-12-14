"""训练牌河/副露的牌面分类器（输入 48x64 正立 crop）。

  PYTHONPATH=. python3 -m tools.advisor.ocr.train_tiles \
      --data data/ocr/tiles_v1.npz --out data/ocr/tile_cnn_v1.pt --holdout 719a4307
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


def frame_of(name: str) -> str:
    return name.split(":")[0]


def augment(x: torch.Tensor) -> torch.Tensor:
    # x: (B,3,64,48) uint8→float 0..1
    if random.random() < 0.8:
        ang = random.uniform(-8, 8)
        theta = torch.tensor([[np.cos(np.radians(ang)), -np.sin(np.radians(ang)), 0],
                              [np.sin(np.radians(ang)), np.cos(np.radians(ang)), 0]],
                             dtype=torch.float32, device=x.device).unsqueeze(0)
        grid = F.affine_grid(theta.expand(x.size(0), -1, -1), x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
    if random.random() < 0.5:
        x = x * random.uniform(0.8, 1.15)
    if random.random() < 0.5:
        x = x + random.uniform(-0.12, 0.12)
    return x.clamp(0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/advisor/data/ocr/tiles_v1.npz")
    ap.add_argument("--out", default="tools/advisor/data/ocr/tile_cnn_v1.pt")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args(argv)

    d = np.load(a.data)
    X, y, names = d["X"], d["y"], [str(n) for n in d["names"]]
    games = np.asarray([frame_of(n) for n in names])
    if a.holdout:
        val = games == a.holdout
    else:
        gs = sorted(set(games.tolist()))
        random.shuffle(gs)
        val = np.isin(games, gs[:max(1, len(gs) // 5)])
    tr = ~val
    print(f"crops={len(y)} train={tr.sum()} val={val.sum()} classes={len(set(y.tolist()))} "
          f"val_games={sorted(set(games[val].tolist()))}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net(len(CLASSES)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt = torch.from_numpy(X[tr]).permute(0, 3, 1, 2).float().div_(255.0)
    yt = torch.from_numpy(y[tr])
    Xv = torch.from_numpy(X[val]).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
    yv = torch.from_numpy(y[val]).to(dev)

    best = 0.0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(yt))
        cor = tot = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            xb = augment(Xt[idx].to(dev))
            yb = yt[idx].to(dev)
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
            cor += (logits.argmax(1) == yb).sum().item(); tot += len(yb)
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = net(Xv).argmax(1)
            vacc = (pred == yv).float().mean().item()
        if vacc > best + 1e-9:
            best = vacc
            torch.save({"state": net.state_dict(), "classes": CLASSES, "val_acc": best}, a.out)
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"ep{ep:3d} train={cor/max(1,tot):.4f} val={vacc:.4f} best={best:.4f}", flush=True)

    net.load_state_dict(torch.load(a.out, map_location=dev)["state"]); net.eval()
    with torch.no_grad():
        pred = net(Xv).argmax(1).cpu().numpy()
    from collections import Counter
    bad = Counter()
    for i, (p, t) in enumerate(zip(pred, y[val])):
        if p != t:
            bad[(CLASSES[t], CLASSES[p])] += 1
    print("FINAL val_acc=%.4f (%d crops)" % ((pred == y[val]).mean(), val.sum()))
    for (t, p), n in bad.most_common(12):
        print(f"  {t} -> {p}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
