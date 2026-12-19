#!/usr/bin/env python3
"""合并旧 tiles_v1 + 今日新样本，微调牌面分类器并按局留出验证。

  python3 -m tools.advisor.ocr.train_tiles_v3 \
      --base tools/advisor/data/ocr/tiles_v1.npz \
      --extra tools/advisor/data/ocr/tiles_extra_261219.npz \
      --holdout c27d --out tools/advisor/data/ocr/tiles_v3.pt
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.advisor.ocr.labels import CLASSES
from tools.advisor.ocr.tiles import Net


def _augment(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    sx = (torch.rand(b, device=x.device) * 2 - 1) * 3.0
    sy = (torch.rand(b, device=x.device) * 2 - 1) * 3.0
    th = torch.zeros(b, 2, 3, device=x.device)
    th[:, 0, 0] = 1.0
    th[:, 1, 1] = 1.0
    th[:, 0, 2] = sx * 2.0 / w
    th[:, 1, 2] = sy * 2.0 / h
    grid = F.affine_grid(th, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    out = out * (0.82 + 0.36 * torch.rand(b, 1, 1, 1, device=x.device))
    out = out + 0.12 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    return out.clamp(0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="tools/advisor/data/ocr/tiles_v1.npz")
    ap.add_argument("--extra", default="tools/advisor/data/ocr/tiles_extra_261219.npz")
    ap.add_argument("--holdout", default="c27d", help="逗号分隔的 tag")
    ap.add_argument("--out", default="tools/advisor/data/ocr/tiles_v3.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--init", default="tools/advisor/data/ocr/tiles_v1.pt")
    ap.add_argument("--meld-weight", type=float, default=1.5)
    a = ap.parse_args(argv)

    ds = [np.load(a.base), np.load(a.extra)]
    X = np.concatenate([d["X"] for d in ds], 0)
    y = np.concatenate([d["y"] for d in ds], 0)
    names = np.asarray([str(n) for d in ds for n in d["names"]])
    tags = np.asarray([n.split(":")[0] for n in names])
    holds = [s.strip() for s in a.holdout.split(",") if s.strip()]
    val = np.isin(tags, holds)
    tr = ~val
    is_meld = np.asarray([":meld:" in n for n in names])
    # meld 样本少；训练集复制一份（验证集绝不重复）
    rep_idx = np.where(tr & is_meld)[0]
    if a.meld_weight > 1.0:
        extra_n = int(round(len(rep_idx) * (a.meld_weight - 1.0)))
        if extra_n > 0:
            pick = np.random.default_rng(0).choice(rep_idx, extra_n, replace=True)
            tr_idx = np.concatenate([np.where(tr)[0], pick])
        else:
            tr_idx = np.where(tr)[0]
    else:
        tr_idx = np.where(tr)[0]
    rng = np.random.default_rng(0)
    rng.shuffle(tr_idx)
    print("all", len(y), "train", len(tr_idx), "val", int(val.sum()),
          "val_tags", Counter(tags[val].tolist()), "classes", len(set(y.tolist())), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    net = Net(len(CLASSES)).to(dev)
    if a.init and Path(a.init).exists():
        ck = torch.load(a.init, map_location=dev)
        net.load_state_dict(ck["state"])
        print("init", a.init, "prev_classes", len(ck.get("classes", [])), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt = torch.from_numpy(X[tr_idx]).permute(0, 3, 1, 2).float().div_(255.0)
    yt = torch.from_numpy(y[tr_idx])
    Xv = torch.from_numpy(X[val]).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
    yv = torch.from_numpy(y[val]).to(dev)
    v_meld = is_meld[val]
    best = -1.0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(yt))
        cor = tot = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            xb = _augment(Xt[idx].to(dev))
            yb = yt[idx].to(dev)
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
            cor += (logits.argmax(1) == yb).sum().item(); tot += len(yb)
        sched.step()
        net.eval()
        with torch.no_grad():
            prob = torch.softmax(net(Xv), 1)
            pred = prob.argmax(1)
            vacc = (pred == yv).float().mean().item()
            vm = (pred[v_meld] == yv[v_meld]).float().mean().item() if v_meld.any() else 0.0
            vr = (pred[~v_meld] == yv[~v_meld]).float().mean().item() if (~v_meld).any() else 0.0
        print(f"ep{ep:2d} train={cor/max(1,tot):.4f} val={vacc:.4f} val_river={vr:.4f} val_meld={vm:.4f}", flush=True)
        if vacc > best + 1e-9:
            best = vacc
            torch.save({"state": net.state_dict(), "classes": CLASSES, "val_acc": best,
                        "holdout": holds}, a.out)
    print("saved", a.out, "best", best, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
