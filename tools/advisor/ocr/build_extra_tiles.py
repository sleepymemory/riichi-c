#!/usr/bin/env python3
"""从 compare 的显示帧 + 牌谱真值切今日牌面样本（牌河/副露）。

与 build_tiles.py 的旧录制不同，这里直接用 compare 行里的 frame（悬浮窗
实际显示的那一帧）对齐决策状态，因此不会因为动画/思考时间错位。

  python3 -m tools.advisor.ocr.build_extra_tiles \
      --out tools/advisor/data/ocr/tiles_extra_261219.npz
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor import paipu as P
from tools.advisor.ocr import layout as L
from tools.advisor.ocr.labels import CLS, canon
from tools.advisor.ocr.tiles import prepare
from tools.advisor.recognize import Recognizer, RED_NAMES, ROT

SIDES = ("self", "right", "top", "left")
SIDE_IDX = {"self": 0, "right": 1, "top": 2, "left": 3}
RAW_OLD = Path("/mnt/c/Users/Guoch/dsh_sessions")
GAMES = [
    ("d40c", "compare-261219.json", "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json", 2,
     "ms-2026-12-19-1525"),
    ("ee90", "compare-261219-ee90.json", "261219-ee90d85b-0546-4546-8607-e486f5245248.json", 1,
     "ms-2026-12-19-1600"),
    ("5e3b", "compare-261219-5e3b.json", "261219-5e3bb567-7431-4cc0-a594-1d3e8bef83d0.json", 2,
     "ms-2026-12-19-1600"),
    ("c27d", "compare-261219-c27d-c.json", "261219-c27d96a2-1f86-46ab-93b7-5ccaadccc0c2.json", 1,
     "ms-2026-12-19-1953"),
    ("c010", "compare-261219-c010-d.json", "261219-c010fb42-1f66-4069-aba9-6db1583f6e64.json", 2,
     "ms-2026-12-19-2031"),
]


def _group_compatible(g, m):
    n = len(g)
    k = len(m["tiles"])
    return n == k or (k == 4 and n == 2)


def _meld_groups(side, slots, arr, exp):
    """返回 [(boxes, expected_meld)] 或 None。"""
    if side == "self":
        groups = L.self_meld_groups(arr, slots)
        order = exp
    elif side in ("left", "right"):
        order = list(reversed(exp)) if side == "left" else exp
        groups = None
        for gs in L.group_melds_vertical_variants(slots, arr, min_size=3):
            if len(gs) == len(order) and all(_group_compatible(g, m) for g, m in zip(gs, order)):
                groups = gs
                break
        if groups is None:
            return None
    else:
        raw = L.group_melds(slots, min_size=3)
        groups = []
        for g in raw:
            i = 0
            while i < len(g):
                rem = len(g) - i
                step = 4 if rem == 4 else 3
                part = g[i:i + step]
                if len(part) >= 3:
                    groups.append(part)
                i += step
        order = exp
        if len(groups) != len(order) or not all(_group_compatible(g, m) for g, m in zip(groups, order)):
            return None
    if len(groups) != len(order):
        return None
    if not all(_group_compatible(g, m) for g, m in zip(groups, order)):
        return None
    return list(zip(groups, order))


def _chi_labels(side, m):
    t = list(m["tiles"])
    if side == "left":
        # 左家副露在画面里 y 从上到下 = 杠/吃组序；吃牌内部 called 在最前。
        return [t[-1]] + t[:-1]
    if side == "right":
        # 右家旋转 270°：从上到下 = consumed 反向 + called。
        return list(reversed(t[:-1])) + [t[-1]]
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tools/advisor/data/ocr/tiles_extra_261219.npz")
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args(argv)

    rec = Recognizer()  # 仅用于选择牌河 crop 的朝向
    X, y, names = [], [], []
    stats = Counter()

    for tag, comp_fn, paipu_fn, me, raw_name in GAMES:
        comp = json.loads((Path("tools/advisor/data/live") / comp_fn).read_text())
        doc = P.load(Path("tools/advisor/data/paipu") / paipu_fn, me, None).result()
        decs = doc["decisions"]
        raw = RAW_OLD / raw_name
        rows = comp.get("rows", [])
        if a.max_rows:
            rows = rows[:a.max_rows]
        for row in rows:
            fr = row.get("frame")
            if not fr:
                continue
            i = row.get("i")
            if i is None or i >= len(decs):
                continue
            st = decs[i]["state"]
            img_path = raw / fr
            if not img_path.exists():
                stats[f"{tag}:no_frame"] += 1
                continue
            arr = np.asarray(L.norm_image(Image.open(img_path).convert("RGB")))

            # ---- 牌河 ----
            for side in SIDES:
                exp = [canon(r["tile"]) for r in st["rivers"][SIDE_IDX[side]]]
                slots = [tuple(int(v) for v in b[:4]) for b in L.river_slots(arr, side)]
                if len(slots) != len(exp):
                    stats[f"{tag}:{side}:river_cnt"] += 1
                    continue
                faces = []
                if side != "self":
                    for f in L._faces_in(arr, L.RIVER_REGION[side], min_area=1200, min_side=20,
                                         strict=True):
                        b = tuple(int(v) for v in f[:4])
                        if side in ("left", "right"):
                            if b[2] - b[0] < 45 or (b[2] - b[0]) <= (b[3] - b[1]):
                                continue
                        else:
                            if b[3] - b[1] < 45:
                                continue
                        faces.append(b)
                used = set()
                boxes = []
                for s in slots:
                    box = s
                    if faces:
                        c = ((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)
                        best, bd = None, 1e9
                        for k, f in enumerate(faces):
                            if k in used:
                                continue
                            d = ((f[0] + f[2]) / 2 - c[0]) ** 2 + ((f[1] + f[3]) / 2 - c[1]) ** 2
                            if d < bd:
                                best, bd = k, d
                        if best is not None and bd < 45 * 45:
                            used.add(best)
                            box = faces[best]
                    boxes.append(box)
                rots = (0,) if side == "self" else (ROT[side], 0)
                for b, want in zip(boxes, exp):
                    if b[2] - b[0] < 20 or b[3] - b[1] < 20:
                        continue
                    crop = arr[b[1]:b[3], b[0]:b[2]]
                    for rr in rots:
                        X.append(prepare(crop, rot=rr))
                        y.append(CLS.get(want, 0))
                        names.append(f"{tag}:{side}:river:{i}")
                        stats[f"{tag}:{side}:river"] += 1

            # ---- 副露 ----
            for side in SIDES:
                exp = st["melds"][SIDE_IDX[side]]
                if not exp:
                    continue
                slots = [tuple(int(v) for v in b[:4]) for b in L.meld_slots(arr, side)]
                pairs = _meld_groups(side, slots, arr, exp)
                if pairs is None:
                    stats[f"{tag}:{side}:meld_shape"] += 1
                    continue
                for g, m in pairs:
                    if len(g) == len(m["tiles"]):
                        labels = list(m["tiles"])
                    elif len(m["tiles"]) == 4 and len(g) == 2:
                        labels = [m["tiles"][0], m["tiles"][0]]
                    else:
                        continue
                    if m["type"] == "chi":
                        labels = _chi_labels(side, m)
                    for b, want in zip(g, labels):
                        x0, y0, x1, y1 = b
                        if x1 - x0 < 15 or y1 - y0 < 15:
                            continue
                        crop = arr[y0:y1, x0:x1]
                        # 副露在画面上有不同朝向；四个方向都喂给分类器。
                        for rr in (0, 90, 180, 270):
                            X.append(prepare(crop, rot=rr))
                            y.append(CLS.get(canon(want), 0))
                            names.append(f"{tag}:{side}:meld:{i}")
                            stats[f"{tag}:{side}:meld"] += 1
        print(tag, {k: v for k, v in stats.items() if k.startswith(tag + ":")}, flush=True)

    Xa = np.stack(X) if X else np.zeros((0, 64, 48, 3), np.uint8)
    ya = np.asarray(y, np.int64)
    np.savez_compressed(a.out, X=Xa, y=ya, names=np.asarray(names))
    print("saved", a.out, Xa.shape, "per_tag", Counter(str(n).split(":")[0] for n in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
