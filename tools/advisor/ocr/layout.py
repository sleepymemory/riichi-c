"""对局客户端截图布局（2586x1511 基准分辨率）与牌面检测。

坐标全部由 2026-12-13 的 session（ms-2026-12-13-1218）实测：
- 手牌：13 张从 x=311 起，牌宽 121、节距 127.2；第 14 张（摸牌）在 x≈1995，
  且因抬起而顶边更高 → 用“牌顶橙色条”检测，不受牌面花纹干扰；
- 牌河：四家各自从“靠圆盘”一侧往“靠自己”一侧、每行/列 6 张生长，矩形网格；
- 副露：自家右下靠手牌，上家左上横排；下家/对家本 session 无样本，按对称估计（TODO）；
- 宝牌指示牌：左上角面板里唯一正面朝上的牌（其余是橙色牌背）。

性能：手牌/牌河/宝牌都是纯 numpy 阈值 + 固定网格，单帧 <5ms；副露用连通域（小区域）。
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

BASE_W, BASE_H = 2586, 1511

# ---------------------------------------------------------------- 牌河网格
# 每侧 (x0, y0, dx, dy, w, h)：第 i 张的 (row, col) 见 _rc()
#   self : row=i//6（往下长），col=i%6
#   right: col=i//6（往右长），row=i%6（往上长）
#   top  : row=i//6（往上长），col=i%6（往左长）
#   left : col=i//6（往左长），row=i%6（往下长）
RIVER_GEOM = {
    "self": dict(x0=1039, y0=783, dx=82.6, dy=80.0, w=80, h=80, rot=0),
    "right": dict(x0=1533, y0=710, dx=107.0, dy=-52.0, w=96, h=50, rot=90),
    "top": dict(x0=1436, y0=380, dx=-71.0, dy=-60.0, w=68, h=50, rot=180),
    "left": dict(x0=946, y0=445, dx=-103.0, dy=52.0, w=96, h=50, rot=270),
}
RIVER_REGION = {
    "self": (1000, 760, 1600, 1060),
    "right": (1500, 430, 1790, 800),
    "top": (1055, 300, 1550, 460),
    "left": (790, 425, 1060, 800),
}
RIVER_PRESENCE_TH = 0.45

# ---------------------------------------------------------------- 中央圆盘
CENTER_BOX = (1080, 545, 1510, 800)
BOX_KYOKU = (1234, 572, 1360, 622)
BOX_WALL = (1234, 626, 1360, 674)
BOX_SCORE = {
    0: (1236, 684, 1350, 718),
    1: (1387, 574, 1431, 660),
    2: (1236, 528, 1344, 560),
    3: (1156, 571, 1204, 668),
}
ROT_SCORE = {0: 0, 1: -90, 2: 180, 3: 90}
# 兼容别名
KYOKU_ROW, WALL_ROW, SCORE_BOXES, SCORE_ROT = BOX_KYOKU, BOX_WALL, BOX_SCORE, ROT_SCORE

# ---------------------------------------------------------------- 宝牌指示牌
DORA_REGION = (25, 85, 400, 215)
DORA_SLOTS = [(43, 96, 103, 175), (128, 96, 188, 175), (213, 96, 273, 175),
              (298, 96, 358, 175), (383, 96, 443, 175)]

# ---------------------------------------------------------------- 手牌
HAND_X0, HAND_PITCH, HAND_W, HAND_FACE_H, HAND_Y0 = 310, 127.2, 121, 178, 1294
HAND_REGION = (250, 1240, 2170, 1500)
HAND_DRAW_X = 1995
HAND_TOP_BAND = (1198, 1312)

# ---------------------------------------------------------------- 副露区域
MELD_REGION = {
    # 暗杠显示为「橙背 + 两张正面 + 橙背」，整组从 x≈1970 开始；
    # 旧区域从 2085 起会把左侧橙背切掉，导致只看到 2 张正面而被当成无效副露。
    "self": (1950, 1290, 2586, 1500),   # 实测 f0315：吃 2109-2443；当前暗杠 1970-2440
    "top": (300, 40, 720, 215),         # 实测 f0094：对家两个碰在左上角（旋转）
    # TODO 本 session 没有上家/下家的副露样本，下面按对称位置猜，默认关闭以避开假阳性
    "left": None,
    "right": None,
}
MELD_ROT = {"self": 0, "left": 90, "right": 90, "top": 180}


def is_table(arr) -> bool:
    """快速判断是否在牌桌上：中央盘「余」字与余牌数字是青色，菜单里没有。"""
    r = arr[615:665, 1235:1310]
    m = (r[..., 0] < 110) & (r[..., 1] > 120) & (r[..., 2] > 110)
    return int(m.sum()) > 100


def _as_arr(img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        return img
    return np.asarray(img.convert("RGB"))


def norm_image(img: Image.Image) -> Image.Image:
    """把任意尺寸的客户端截图归一化到 2586x1511。"""
    if img.size == (BASE_W, BASE_H):
        return img
    return img.resize((BASE_W, BASE_H), Image.BILINEAR)


def _bright(arr) -> np.ndarray:
    mn = arr.min(axis=2)
    mx = arr.max(axis=2)
    return (mn > 130) & ((mx - mn) < 90)


def _runs(mask1d, min_w=25):
    out, s = [], None
    for i, v in enumerate(mask1d.tolist()):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= min_w:
                out.append((s, i))
            s = None
    if s is not None and len(mask1d) - s >= min_w:
        out.append((s, len(mask1d)))
    return out


def _faces_in(img_rgb, box, min_area=900, min_side=24):
    """在 box 内找白色牌面（扫描线连通域，用于副露这种位置不固定的区域）。"""
    arr = _as_arr(img_rgb)
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(arr.shape[1], x1), min(arr.shape[0], y1)
    mask = _bright(arr[y0:y1, x0:x1])
    out = []
    for (bx0, by0, bx1, by1, n) in _components(mask, min_area=min_area):
        bw, bh = bx1 - bx0, by1 - by0
        if bw < min_side or bh < min_side:
            continue
        if not (0.35 < bw / bh < 2.8):
            continue
        # 牌背（橙面+浅色边框）也会形成一个亮色连通域，但内部亮像素很少；
        # 正常牌面的亮区填充率约 0.6，这里挡掉牌背，避免把暗杠读成 3 张副露。
        if n < 0.30 * bw * bh:
            continue
        out.append((x0 + bx0, y0 + by0, x0 + bx1, y0 + by1, n))
    return out


def hand_slots(img):
    """返回 [(box, raised)]，按 x 从左到右；box 为牌面（不含顶边橙条）。

    用牌顶橙色条定位：每张牌顶边是橙色 (r≈200,g≈125,b≈40)，摸牌抬起时顶边更高，
    但仍在 1245..1305 的扫描带里。
    """
    arr = _as_arr(img)
    r = arr[..., 0].astype(np.int16)
    g = arr[..., 1].astype(np.int16)
    b = arr[..., 2].astype(np.int16)
    orange = (r > 175) & (g > 95) & (g < 210) & (b < 100)
    y0, y1 = HAND_TOP_BAND
    band = orange[y0:y1, :].max(axis=0)
    raw = _runs(band, min_w=20)
    # 牌顶橙条偶尔被高光/相邻牌切开，先合并 <20px 的缝，再按宽度过滤
    merged = []
    for (a, b) in raw:
        if merged and a - merged[-1][1] < 20 and b - merged[-1][0] <= 140:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    runs = [x for x in merged if x[1] - x[0] >= 55 and 280 <= x[0] <= 2160]
    out = []
    for (xa, xb) in runs:
        cols = orange[y0:y1, xa:xb]
        ys = np.nonzero(cols.any(axis=1))[0]
        top = int(y0 + (ys.min() if len(ys) else 40))
        face = (xa, top + 8, xb, top + 8 + HAND_FACE_H)
        out.append((face, top < 1280))
    return out


def _rc(side, i):
    if side in ("self", "top"):
        return i // 6, i % 6
    return i % 6, i // 6


def river_cell(side, i):
    gp = RIVER_GEOM[side]
    row, col = _rc(side, i)
    x = int(round(gp["x0"] + col * gp["dx"]))
    y = int(round(gp["y0"] + row * gp["dy"]))
    return (x, y, x + gp["w"], y + gp["h"])


def _erode(mask: np.ndarray, k: int = 1) -> np.ndarray:
    for _ in range(k):
        mask = mask & np.roll(mask, 1, 0) & np.roll(mask, -1, 0) \
                     & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    return mask


def _components(mask: np.ndarray, min_area: int = 900):
    """扫描线 + 并查集连通域（比逐像素 BFS 快一个量级）。"""
    h, w = mask.shape
    runs = []          # (y, x0, x1)
    ids = []           # 每行 run id 列表
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    prev = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        d = np.diff(row.astype(np.int8))
        starts = list(np.nonzero(d == 1)[0] + 1)
        ends = list(np.nonzero(d == -1)[0] + 1)
        if row[0]:
            starts = [0] + starts
        if row[-1]:
            ends = ends + [w]
        cur = []
        j = 0
        for (a, b) in zip(starts, ends):
            rid = len(runs) + len(cur)
            cur.append(rid)
        base = len(runs)
        runs.extend([(y, a, b) for (a, b) in zip(starts, ends)])
        parent.extend(range(base, base + len(cur)))
        # 与上一行重叠的 run 合并
        i = k = 0
        while i < len(prev) and k < len(cur):
            pa, pb = runs[prev[i]][1], runs[prev[i]][2]
            ca, cb = runs[base + k][1], runs[base + k][2]
            if pb <= ca:
                i += 1
            elif cb <= pa:
                k += 1
            else:
                union(prev[i], base + k)
                if pb < cb:
                    i += 1
                else:
                    k += 1
        prev = cur
    groups = {}
    for rid, (y, a, b) in enumerate(runs):
        r = find(rid)
        g = groups.get(r)
        if g is None:
            groups[r] = [b - a, a, y, b, y]
        else:
            g[0] += b - a
            if a < g[1]: g[1] = a
            if b > g[3]: g[3] = b
            if y > g[4]: g[4] = y
    out = [(g[1], g[2], g[3] + 1, g[4] + 1, g[0]) for g in groups.values() if g[0] >= min_area]
    return out


RIVER_DETECT = {
    "self": (960, 745, 1620, 1050, 0),
    "right": (1500, 420, 1830, 830, 90),
    "top": (1040, 240, 1560, 475, 180),
    "left": (600, 405, 1080, 930, 270),
}
# (w 最小, w 最大, h 最小, h 最大, 宽高比下限, 上限)
RIVER_FILTER = {
    "self": (60, 95, 60, 105, 0.6, 1.3),
    "top": (55, 80, 45, 85, 0.7, 1.7),
    "right": (82, 118, 38, 82, 1.1, 2.5),
    "left": (75, 120, 38, 82, 1.1, 2.5),
}


def _cluster(items, key, gap):
    """按 1D 坐标聚类（相邻差值 > gap 断开）。"""
    if not items:
        return []
    items = sorted(items, key=key)
    groups = [[items[0]]]
    for it in items[1:]:
        if key(it) - key(groups[-1][-1]) > gap:
            groups.append([it])
        else:
            groups[-1].append(it)
    return groups


def river_tiles(img, side):
    """牌河：腐蚀断开相邻牌面 → 连通域 → 按各家的读取顺序排序。

    顺序（f0239 与牌谱逐张核对过）：
      self : 行从上到下（靠圆盘那行先），行内从左到右
      top  : 行从上到下，行内从右到左
      right: 列从左到右，列内从下到上
      left : 列从右到左，列内从上到下
    """
    arr = _as_arr(img)
    x0, y0, x1, y1, _ = RIVER_DETECT[side]
    bright = _bright(arr[y0:y1, x0:x1])
    comps = _components(_erode(bright, 1), min_area=1400)
    wmin, wmax, hmin, hmax, amin, amax = RIVER_FILTER[side]
    boxes = []
    for (a, b, c, d, n) in comps:
        w, h = c - a, d - b
        if not (wmin <= w <= wmax and hmin <= h <= hmax):
            continue
        if not (amin <= w / max(1, h) <= amax):
            continue
        boxes.append((x0 + a, y0 + b, x0 + c, y0 + d))
    if not boxes:
        return []
    if side in ("self", "top"):
        rows = _cluster(boxes, lambda b: (b[1] + b[3]) / 2, 35)
        rows.sort(key=lambda g: min((b[1] + b[3]) / 2 for b in g), reverse=(side == "top"))
        out = []
        for g in rows:
            g.sort(key=lambda b: (b[0] + b[2]) / 2, reverse=(side == "top"))
            out += g
        return out[:18]
    cols = _cluster(boxes, lambda b: (b[0] + b[2]) / 2, 45)
    cols.sort(key=lambda g: min((b[0] + b[2]) / 2 for b in g), reverse=(side == "left"))
    out = []
    for g in cols:
        g.sort(key=lambda b: (b[1] + b[3]) / 2, reverse=(side == "right"))
        out += g
    return out[:18]


def river_slots(img, side):
    """固定格位 + 亮度判存在：比连通域稳（旋转/空洞/遮挡都不影响计数）。

    空格位与「被鸣走的空洞」都不亮，天然只保留打出的牌；
    i 的顺序由 RIVER_GEOM 的 dx/dy 方向决定，与 river_tiles 一致。
    """
    arr = _as_arr(img)
    gp = RIVER_GEOM[side]
    boxes = []
    for i in range(18):
        row, col = _rc(side, i)
        x = int(round(gp["x0"] + col * gp["dx"]))
        y = int(round(gp["y0"] + row * gp["dy"]))
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(arr.shape[1], x + gp["w"]), min(arr.shape[0], y + gp["h"])
        if x1 - x0 < 30 or y1 - y0 < 30:
            continue
        box = arr[y0 + 6:y1 - 6, x0 + 6:x1 - 6]
        if box.size == 0:
            continue
        m = (box.min(axis=2) > 150) & ((box.max(axis=2) - box.min(axis=2)) < 70)
        if float(m.mean()) > 0.35:
            boxes.append((x0, y0, x1, y1))
    return boxes


def meld_slots(img, side):
    region = MELD_REGION.get(side)
    if region is None:
        return []
    arr = _as_arr(img)
    faces = _faces_in(arr, region, min_area=1200, min_side=26)
    boxes = [tuple(int(v) for v in f[:4]) for f in faces]
    return sorted(boxes, key=lambda f: (f[1] if side != "self" else f[0], f[0]))


def group_melds(slots, gap: int = 26, min_size: int = 3):
    """把沿 x 轴相邻的副露牌分成若干组。

    普通吃/碰为 3 张；暗杠在画面里只有两张正面（另两张是橙背），
    自家调用时可传 min_size=2，再由识别器用橙背像素确认。
    """
    if not slots:
        return []
    xs = sorted(slots, key=lambda f: f[0])
    groups = [[xs[0]]]
    for f in xs[1:]:
        prev = groups[-1][-1]
        if f[0] - prev[2] <= gap:
            groups[-1].append(f)
        else:
            groups.append([f])
    return [g for g in groups if len(g) >= min_size]


def dora_slots(img):
    """宝牌指示牌：左上角面板里唯一一张正面朝上的牌。"""
    arr = _as_arr(img)
    faces = _faces_in(arr, DORA_REGION, min_area=2500, min_side=50)
    faces = sorted(faces, key=lambda f: -f[4])
    return faces[:1]
