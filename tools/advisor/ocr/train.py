"""手牌 OCR 小网络：34 类（m1-9,p1-9,s1-9,东南西北白发中）。

数据: build_dataset.py 产出的 hand.npz（X: N x 64 x 48 x 3, y: N, names: N）。
按“帧”切训练/验证集，避免同一帧的手牌泄漏。
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .build_dataset import CLASSES


def frame_of(name: str) -> str:
    return name.split(":")[0]


class Net(nn.Module):
    def __init__(self, n_cls: int = len(CLASSES)):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.h = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3),
                               nn.Linear(128, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


def augment(x: torch.Tensor) -> torch.Tensor:
    # x: B,3,64,48 float [0,1]
    b = x.shape[0]
    # 随机平移 ±3px
    sx = torch.randint(-3, 4, (b,)).to(x.device)
    sy = torch.randint(-3, 4, (b,)).to(x.device)
    out = x.clone()
    for i in range(b):
        out[i] = torch.roll(out[i], shifts=(int(sy[i]), int(sx[i])), dims=(1, 2))
    # 亮度/对比度
    out = out * (0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=x.device)) + 0.1 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    return out.clamp(0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/advisor/data/ocr/hand.npz")
    ap.add_argument("--out", default="tools/advisor/data/ocr/hand_cnn.pt")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    d = np.load(a.data, allow_pickle=True)
    X = d["X"].astype(np.float32) / 255.0
    y = d["y"].astype(np.int64)
    names = d["names"]
    if len(y) == 0:
        print("empty dataset")
        return 1

    frames = sorted({frame_of(n) for n in names})
    random.shuffle(frames)
    n_val = max(1, int(len(frames) * 0.2))
    val_frames = set(frames[:n_val])
    val_idx = [i for i, n in enumerate(names) if frame_of(n) in val_frames]
    tr_idx = [i for i, n in enumerate(names) if frame_of(n) not in val_frames]
    print(f"frames={len(frames)} train_crops={len(tr_idx)} val_crops={len(val_idx)} classes={len(set(y.tolist()))}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt = torch.from_numpy(X[tr_idx]).permute(0, 3, 1, 2)
    yt = torch.from_numpy(y[tr_idx])
    Xv = torch.from_numpy(X[val_idx]).permute(0, 3, 1, 2).to(dev)
    yv = torch.from_numpy(y[val_idx]).to(dev)

    best = 0.0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(tr_idx))
        tot = cor = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            xb = augment(Xt[idx].to(dev))
            yb = yt[idx].to(dev)
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += len(yb)
            cor += (logits.argmax(1) == yb).sum().item()
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = net(Xv).argmax(1)
            vacc = (pred == yv).float().mean().item()
        if vacc >= best:
            best = vacc
            torch.save({"state": net.state_dict(), "classes": CLASSES, "val_acc": best}, a.out)
        if ep % 20 == 0 or ep == a.epochs - 1:
            print(f"ep{ep:4d} train_acc={cor/max(1,tot):.4f} val_acc={vacc:.4f} best={best:.4f}", flush=True)

    net.load_state_dict(torch.load(a.out, map_location=dev)["state"])
    net.eval()
    with torch.no_grad():
        pred = net(Xv).argmax(1).cpu().numpy()
    yv_np = yv.cpu().numpy()
    print(f"FINAL val_acc={best:.4f}  ({len(yv_np)} crops)")
    for c, i in sorted(((c, i) for i, c in enumerate(CLASSES))):
        m = yv_np == i
        if m.sum():
            print(f"  {c:2s} n={int(m.sum()):3d} acc={(pred[m] == yv_np[m]).mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
