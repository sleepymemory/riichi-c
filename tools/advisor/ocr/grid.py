"""固定网格手牌切分（2586x1511 对局截图）。

实测几何（ms2024 / ms2045，全部帧一致）：
  - 13 张主槽左对齐：x0 = 311 + k*126.5 (k=0..12)，牌面宽 121，y = 1306..1465；
  - 14 张时摸牌单独一列：x0 = 1995（主槽末尾 1829 之后隔开）；
  - 牌顶亮边 y=1242 的那张是鼠标悬停/已选的动作牌，位置随机，不影响牌面。

主路径只用固定网格；find_slots 只用来校验检测到的槽数。
不同窗口尺寸（非 2586x1511）一律拒绝。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

W, H = 2586, 1511
LEFT = 311.0
PITCH = 126.5
TILE_W = 121
TOP = 1306
BOTTOM = 1465
DRAWN_GAP = 166.0        # 摸牌列 x0 - 末尾主槽 x0
N_MAIN = 13

# 判定亮边的阈值（与 slots.py 一致）
BRIGHT = 190.0


@dataclass
class Grid:
    left: float = LEFT
    pitch: float = PITCH
    tile_w: int = TILE_W
    top: int = TOP
    bottom: int = BOTTOM
    face_h: int = 178          # 与 ocr/tiles.py 的训练裁法一致
    top_pad: int = 8
    drawn_x: float = LEFT + (N_MAIN - 1) * PITCH + DRAWN_GAP

    def xs(self, n: int, drawn_right: bool = True) -> list[float]:
        if n not in (N_MAIN, N_MAIN + 1):
            raise ValueError(f"只支持 13/14 张，收到 {n}")
        xs = [self.left + round(self.pitch * k) for k in range(N_MAIN)]
        if n == N_MAIN + 1:
            xs.append(int(round(self.drawn_x if drawn_right else self.left - DRAWN_GAP)))
        return xs

    def slots(self, n: int, tops: list[int] | None = None,
              drawn_right: bool = True) -> list[tuple[int, int, int, int]]:
        """返回 n 个 (x0, y0, x1, y1)。tops 为每张牌顶亮边 y（摸牌抬起时更小）。"""
        if tops is not None and len(tops) != n:
            raise ValueError(f"tops 长度 {len(tops)} != n {n}")
        out = []
        for i, x in enumerate(self.xs(n, drawn_right)):
            top = int(tops[i]) if tops is not None else int(self.top)
            y0 = top + self.top_pad
            out.append((int(x), y0, int(x) + self.tile_w, y0 + self.face_h))
        return out


def _runs(mask: np.ndarray, offset: int, minw: int) -> list[tuple[int, int]]:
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


def detect_slots(img: np.ndarray, y0: int = 1280, y1: int = 1500,
                 x0: int = 200, x1: int = 2300, thr: float = BRIGHT) -> list[tuple[int, int, int]]:
    """检测手牌列的亮边（仅校验数量 / 标定）。返回 (x_left, x_right, top_y)。"""
    b = img.astype(np.float32).mean(2)
    band = b[y0:y1, x0:x1] > thr
    col = band.sum(0) > 15
    rs = _runs(col, x0, 40)
    out = []
    for a, c in rs:
        if not (60 <= c - a <= 160):
            continue
        rows = (b[:, a + 5:c - 5] > thr).sum(1)
        ys = np.where(rows > max(20, (c - a) * 0.5))[0]
        ys = ys[(ys > 1200) & (ys < 1500)]
        if not len(ys):
            continue
        out.append((a, c, int(ys.min())))
    return out


def frame_slots(img: np.ndarray, n: int, grid: Grid | None = None
                ) -> list[tuple[int, int, int, int]] | None:
    """每帧优先用检测到的亮边定位（能吸收窗口/DPI 漂移），检测异常再退回固定网格。

    检测规则：亮边数 == n、宽度 60..160、主槽 pitch 在 110..135、left 在 200..420。
    通过则直接用检测框（x=a, 宽 121，y=top+pad，高 178），否则尝试固定网格。
    """
    if not is_supported(img):
        return None
    g = grid or Grid()
    rs = detect_slots(img)
    if len(rs) == n:
        xs = [r[0] for r in rs]
        widths = [r[1] - r[0] for r in rs]
        tops = [r[2] for r in rs]
        main = xs[:13]
        pitch = float(np.median(np.diff(main))) if len(main) > 1 else g.pitch
        ok = (all(60 <= w <= 160 for w in widths) and 110 <= pitch <= 135
              and 200 <= main[0] <= 420)
        if ok:
            return [(a, t + g.top_pad, a + g.tile_w, t + g.top_pad + g.face_h)
                    for (a, _c, t) in rs]
    return None


def calibrate(img: np.ndarray) -> Grid:
    """用一帧实测网格；失败时退回常量。"""
    rs = detect_slots(img)
    if not rs:
        return Grid()
    lefts = [r[0] for r in rs]
    main = [lefts[0]]
    for x in lefts[1:]:
        if abs((x - main[-1]) - PITCH) < 12:
            main.append(x)
    if len(main) < 6:
        return Grid()
    left = float(main[0])
    pitch = float(np.median(np.diff(main))) if len(main) > 1 else PITCH
    last_main = main[-1]
    drawn_x = last_main + DRAWN_GAP
    tops = [r[2] for r in rs]
    main_tops = [r[2] for r in rs if r[0] in main]
    top = int(np.median(main_tops)) if main_tops else TOP
    return Grid(left=left, pitch=round(pitch, 2), top=top,
                drawn_x=round(drawn_x, 2))


def crop(img: np.ndarray, slot, pad: int = 3, size=(48, 64)) -> np.ndarray:
    x0, y0, x1, y1 = slot
    h, w = img.shape[:2]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    return np.asarray(Image.fromarray(img[y0:y1, x0:x1]).resize(size, Image.BILINEAR))


def load_rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def is_supported(img: np.ndarray) -> bool:
    return img.shape[0] == H and img.shape[1] == W
