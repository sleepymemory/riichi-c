"""在扩充后的手牌+牌河数据上训练 37 类牌面分类器（tiles_v1.pt）。

数据来自 expand_dataset.py：
  X (N,64,48,3) uint8 / y / names=f"{frame}:{src}{side}:{tile}"
按帧切验证集，避免同一帧泄漏。
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .tiles import CLASSES, CLS, Net


def frame_of(name: str) -> str:
    return name.split(":")[0]


def augment(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    sx = torch.randint(-2, 3, (b,))
    sy = torch.randint(-2, 3, (b,))
    out = x.clone()
    for i in range(b):
        out[i] = torch.roll(out[i], shifts=(int(sy[i]), int(sx[i])), dims=(1, 2))
    dev = out.device
    out = out * (0.85 + 0.3 * torch.rand(b, 1, 1, 1, device=dev)) + 0.08 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
    return out.clamp(0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", default=None,
                    help="可多次给；默认 hand.npz + hand_v1.npz")
    ap.add_argument("--out", default="tools/advisor/data/ocr/tiles_v1.pt")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    a = ap.parse_args()

    paths = a.data or ["tools/advisor/data/ocr/hand.npz",
                       "tools/advisor/data/ocr/hand_v1.npz",
                       "tools/advisor/data/ocr/river_v1.npz"]
    Xl, yl, nl = [], [], []
    # hand.npz 是 34 类口径（赤五并入 5x）
    for p in paths:
        if not Path(p).exists():
            print("skip missing", p)
            continue
        d = np.load(p, allow_pickle=True)
        names = [str(n) for n in d["names"]]
        y = d["y"]
        if y.dtype.kind in "US":
            y = np.array([CLS[str(v)] for v in y], dtype=np.int64)
        else:
            y = y.astype(np.int64)
        # 34 类旧数据的 index 与 CLASSES 前 34 个一致
        Xl.append(d["X"]); yl.append(y); nl += names
        print(p, d["X"].shape)
    if not Xl:
        print("no data")
        return 1
    X = np.concatenate(Xl).astype(np.float32) / 255.0
    y = np.concatenate(yl)
    names = np.asarray(nl)

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    frames = sorted({frame_of(n) for n in names})
    random.shuffle(frames)
    n_val = max(1, int(len(frames) * a.val_frac))
    val_frames = set(frames[:n_val])
    val_idx = [i for i, n in enumerate(names) if frame_of(n) in val_frames]
    tr_idx = [i for i, n in enumerate(names) if frame_of(n) not in val_frames]
    print(f"frames={len(frames)} crops train={len(tr_idx)} val={len(val_idx)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net(len(CLASSES)).to(dev)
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

    print(f"FINAL val_acc={best:.4f} -> {a.out}")
    net.load_state_dict(torch.load(a.out, map_location=dev)["state"])
    net.eval()
    with torch.no_grad():
        pred = net(Xv).argmax(1).cpu().numpy()
    yv_np = yv.cpu().numpy()
    for i, c in enumerate(CLASSES):
        m = yv_np == i
        if m.sum() >= 3:
            print(f"  {c:3s} n={int(m.sum()):4d} acc={(pred[m] == yv_np[m]).mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
