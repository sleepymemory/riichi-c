"""牌面分类：37 类（34 种 + 赤五 5mr/5pr/5sr）小 CNN + 裁切归一化。

与 build_dataset 的 34 类兼容：内部把赤五当独立类；输出时 5mr 等原样返回。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

SUITS = "mps"
HONORS = ["E", "S", "W", "N", "P", "F", "C"]
CLASSES = [f"{n}{s}" for s in SUITS for n in range(1, 10)] + HONORS + ["5mr", "5pr", "5sr"]
CLS = {c: i for i, c in enumerate(CLASSES)}
RED = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}
BASE_ONLY = [c for c in CLASSES if c not in RED]


def canon(t: str) -> str:
    """赤五并回 5x（34 类口径）。"""
    return RED.get(t, t)


def sort_key(t: str):
    """对局理牌顺序：m→p→s→字，同点数赤五在前。"""
    c = canon(t)
    if len(c) == 2 and c[1] in SUITS:
        return (SUITS.index(c[1]), int(c[0]), 0 if t in RED else 1)
    return (3, HONORS.index(c), 0)


def _red_frac(c: np.ndarray) -> float:
    a = np.asarray(c).astype(np.int16)
    ink = (a.min(2) < 150) | ((a.max(2) - a.min(2)) > 55)
    red = (a[..., 0] - a[..., 1] > 50) & (a[..., 0] - a[..., 2] > 40) & (a[..., 0] > 110)
    n = int(ink.sum())
    return (float((red & ink).sum()) / n) if n > 20 else 0.0


def red_five(rgb: np.ndarray, suit: str | None = None) -> bool:
    """判“赤五”。

    万子：普通 5m 的数字「伍」是黑色、下方「萬」红色，所以只看上部数字区；
    筒/索：普通 5p 是四黑一红心（全字区红占比约 0.31），赤五全红（约 0.9）。
    """
    a = np.asarray(rgb)
    h, w = a.shape[:2]
    if h < 8 or w < 8:
        return False
    if suit == "m":
        return _red_frac(a[int(h * 0.05):int(h * 0.45), int(w * 0.12):int(w * 0.88)]) > 0.55
    return _red_frac(a[int(h * 0.04):int(h * 0.74), int(w * 0.12):int(w * 0.88)]) > 0.6


def prepare(rgb: np.ndarray, rot: float = 0, size=(48, 64)) -> np.ndarray:
    """裁切块 → 旋转 → 统一尺寸（H=64,W=48）uint8。

    立直选牌界面会把手牌整体压暗（牌面白底约 135，而非平时 224），
    直接送分类器会把 9m 读成 5m。这里按亮部白点把压暗的牌面拉回正常亮度；
    普通牌面 p90 已 >=190，不做改动。
    """
    a = np.asarray(rgb)
    if a.size:
        hi = float(np.percentile(a.max(axis=2), 90))
        if hi < 190.0:
            a = np.clip(a.astype(np.float32) * (225.0 / max(hi, 1.0)), 0, 255).astype(np.uint8)
    im = Image.fromarray(np.ascontiguousarray(a))
    if rot:
        im = im.rotate(rot, expand=True)
    if im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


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


class Classifier:
    """批量推理；crops 为 uint8 (N,64,48,3)。"""

    def __init__(self, path: str | Path = "tools/advisor/data/ocr/tiles_v1.pt",
                 device: str | None = None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(path), map_location=self.dev)
        self.classes = ck.get("classes", CLASSES)
        self.net = Net(len(self.classes)).to(self.dev)
        self.net.load_state_dict(ck["state"])
        self.net.eval()

    @torch.no_grad()
    def predict(self, crops: np.ndarray, batch: int = 64):
        """返回 (names, probs[N,K], logits[N,K])。"""
        x = torch.from_numpy(np.asarray(crops, dtype=np.float32).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        outs = []
        for i in range(0, len(x), batch):
            outs.append(self.net(x[i:i + batch].to(self.dev)))
        if not outs:
            return [], np.zeros((0, len(self.classes)), np.float32), np.zeros((0, len(self.classes)), np.float32)
        logits = torch.cat(outs).cpu()
        prob = torch.softmax(logits, 1).numpy()
        idx = prob.argmax(1)
        return [self.classes[i] for i in idx], prob, logits.numpy()
