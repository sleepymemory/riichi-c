"""手牌 OCR 小网络：34 类（m1-9,p1-9,s1-9,东南西北白发中）。

数据: build_verified.py 产出的 hand_v5.npz（X: N x 64 x 48 x 3, y: N, names/game/frame/slot）。
默认按「帧」切训练/验证集（避免同一帧泄漏）；--split-by game 或 --val-games 时按局切，
真正 held-out 整局。训练结束报告每局 crop 准确率与整手全对率。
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
    # 平移用整批 affine_grid+grid_sample 一次完成（逐张 torch.roll 在 GPU 上会
    # 触发上万个 launch，实测把 epoch 拖到 ~3s；这里改向量化后 ~0.05s）。
    b, _, h, w = x.shape
    sx = (torch.rand(b, device=x.device) * 2 - 1) * 3.0   # ±3px
    sy = (torch.rand(b, device=x.device) * 2 - 1) * 3.0
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = sx * 2.0 / w
    theta[:, 1, 2] = sy * 2.0 / h
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    # 亮度/对比度
    out = out * (0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=x.device)) + 0.1 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    return out.clamp(0, 1)


def group_report(pred, y, games, frames, tag):
    """每局 crop 准确率 + 整手（同 game/frame 全部 crop 全对）准确率。"""
    rows = []
    for g in sorted(set(games.tolist())):
        m = games == g
        acc = float((pred[m] == y[m]).mean())
        key = np.array([f"{a}/{b}" for a, b in zip(games[m].tolist(), frames[m].tolist())])
        ok = 0
        tot = 0
        for k in set(key.tolist()):
            mm = key == k
            tot += 1
            ok += int(bool((pred[m][mm] == y[m][mm]).all()))
        rows.append((g, int(m.sum()), acc, ok, tot))
        print(f"  {tag} {g:12s} crops={int(m.sum()):5d} crop_acc={acc:.4f} "
              f"hand_all={ok}/{tot}={ok / max(1, tot):.4f}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/advisor/data/ocr/hand_v5.npz")
    ap.add_argument("--out", default="tools/advisor/data/ocr/hand_cnn_v5.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--split-by", choices=["frame", "game"], default="frame")
    ap.add_argument("--val-games", default="", help="逗号分隔的 game tag，指定 held-out 局")
    ap.add_argument("--val-frac", type=float, default=0.2)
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
    games = d["game"] if "game" in d else np.array([frame_of(n) for n in names])
    frames = d["frame"] if "frame" in d else np.array([frame_of(n).split("/")[-1] for n in names])

    if a.val_games:
        val_games = {s.strip() for s in a.val_games.split(",") if s.strip()}
        val_idx = [i for i, g in enumerate(games) if g in val_games]
        tr_idx = [i for i, g in enumerate(games) if g not in val_games]
        print("held-out games:", sorted(val_games))
    elif a.split_by == "game":
        gs = sorted(set(games.tolist()))
        random.shuffle(gs)
        n_val = max(1, int(len(gs) * a.val_frac))
        val_games = set(gs[:n_val])
        val_idx = [i for i, g in enumerate(games) if g in val_games]
        tr_idx = [i for i, g in enumerate(games) if g not in val_games]
        print("held-out games:", sorted(val_games))
    else:
        fs = sorted({frame_of(n) for n in names})
        random.shuffle(fs)
        n_val = max(1, int(len(fs) * a.val_frac))
        val_frames = set(fs[:n_val])
        val_idx = [i for i, n in enumerate(names) if frame_of(n) in val_frames]
        tr_idx = [i for i, n in enumerate(names) if frame_of(n) not in val_frames]
    print(f"crops={len(y)} train_crops={len(tr_idx)} val_crops={len(val_idx)} "
          f"games={len(set(games.tolist()))} classes={len(set(y.tolist()))}")
    print("train games:", sorted(set(games[tr_idx].tolist())))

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
        if vacc > best + 1e-9:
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
    print("per-game (crop_acc / hand_all):")
    group_report(pred, yv_np, games[val_idx], frames[val_idx], "VAL")
    # 训练集各局（非 held-out，仅供对照）
    with torch.no_grad():
        ptr = net(Xt.to(dev)).argmax(1).cpu().numpy()
    print("per-game TRAIN (seen):")
    group_report(ptr, yt.numpy(), games[tr_idx], frames[tr_idx], "TRAIN")
    for c, i in sorted(((c, i) for i, c in enumerate(CLASSES))):
        m = yv_np == i
        if m.sum():
            print(f"  {c:2s} n={int(m.sum()):3d} acc={(pred[m] == yv_np[m]).mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
