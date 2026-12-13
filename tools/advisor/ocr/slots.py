"""手牌区切分：从一帧里找出底部手牌的每个槽位。

布局（2586x1511）：手牌在底部 y≈1295..1465，牌宽约 115px，节距约 127px，
从左到右 13 张；摸到的第 14 张单独摆在最右、位置略高。
检测用牌顶那条亮边（y≈1300 附近），多行取并集，避免花纹/红五造成的漏检；
若检测数量与期望不符，用固定节距网格兜底。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

BRIGHT = 190.0
TOP_BAND = (0.855, 0.890)   # 相对高度（牌顶亮边）
MIN_TILE_W = 80
X_RANGE = (0.06, 0.85)
PITCH = 127.2
TILE_W = 115


def load_rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _runs(mask: np.ndarray, offset: int = 0, minw: int = 1) -> list[tuple[int, int]]:
    out = []
    s = None
    for i, v in enumerate(mask.tolist()):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= minw:
                out.append((s + offset, i + offset))
            s = None
    if s is not None and len(mask) - s >= minw:
        out.append((s + offset, len(mask) + offset))
    return out


def find_slots(img: np.ndarray, n_expected: int | None = None) -> list[tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    b = img.astype(np.float32).mean(2)
    y0, y1 = int(h * TOP_BAND[0]), int(h * TOP_BAND[1])
    x0, x1 = int(w * X_RANGE[0]), int(w * X_RANGE[1])
    band = b[y0:y1, x0:x1] > BRIGHT
    col = band.any(0)
    runs = _runs(col, x0, MIN_TILE_W)
    # 合并 12px 以内的碎片
    merged: list[tuple[int, int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 12:
            merged[-1] = (merged[-1][0], max(merged[-1][1], r[1]))
        else:
            merged.append(r)
    if n_expected and len(merged) != n_expected and merged:
        start = merged[0][0]
        merged = [(int(start + k * PITCH), int(start + k * PITCH + TILE_W)) for k in range(n_expected)]
    slots = []
    for sx0, sx1 in merged:
        sub = b[:, sx0:max(sx0 + 4, sx1 - 4)]
        rows = (sub > BRIGHT).sum(1) > 4
        ys = _runs(rows, 0, 20)
        ys = [r for r in ys if r[0] > int(h * 0.80)]
        if not ys:
            continue
        ty0, ty1 = max(ys, key=lambda r: r[1] - r[0])
        slots.append((sx0, ty0, sx1, ty1))
    return slots


def crop(img: np.ndarray, slot, pad: int = 3, size=(48, 64)) -> np.ndarray:
    x0, y0, x1, y1 = slot
    h, w = img.shape[:2]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    return np.asarray(Image.fromarray(img[y0:y1, x0:x1]).resize(size, Image.BILINEAR))
