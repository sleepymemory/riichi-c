#!/usr/bin/env python3
"""从对比结果帧 + 牌谱真值切出副露牌样本（只取无杠的 3 张组）。

  python3 -m tools.advisor.ocr.build_meld_extra --out tools/advisor/data/ocr/meld_extra.npz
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
from tools.advisor.ocr.labels import CLASSES, CLS, canon
from tools.advisor.recognize import Recognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tools/advisor/data/ocr/meld_extra.npz")
    a = ap.parse_args()
    games = [
        ("compare-261219-ee90.json", "261219-ee90d85b-0546-4546-8607-e486f5245248.json", 1),
        ("compare-261219-5e3b.json", "261219-5e3bb567-7431-4cc0-a594-1d3e8bef83d0.json", 2),
        ("compare-261219.json", "261219-d40cb240-517b-4b36-b10d-694fd5c2a91f.json", 2),
    ]
    raw = Path("/mnt/c/Users/Guoch/dsh_sessions/ms-2026-12-19-1600")
    raw_old = Path("/mnt/c/Users/Guoch/dsh_sessions/ms-2026-12-19-1525")
    X, y, names = [], [], []
    stats = Counter()
    for comp_fn, paipu_fn, me in games:
        comp = json.loads((Path("tools/advisor/data/live") / comp_fn).read_text())
        doc = P.load(Path("tools/advisor/data/paipu") / paipu_fn, me, None).result()
        decs = doc["decisions"]
        for row in comp.get("rows", []):
            fr = row.get("frame")
            if not fr:
                continue
            i = row["i"]
            st = decs[i]["state"]
            img = raw / fr
            if not img.exists():
                img = raw_old / fr
            if not img.exists():
                continue
            arr = np.asarray(L.norm_image(Image.open(img).convert("RGB")))
            for k, side in enumerate(("self", "right", "top", "left")):
                exp = st["melds"][k]
                if not exp or any(len(m["tiles"]) != 3 for m in exp):
                    continue
                slots = [tuple(int(v) for v in b[:4]) for b in L.meld_slots(arr, side)]
                if side == "self":
                    groups = L.self_meld_groups(arr, slots)
                    order = exp
                elif side in ("left", "right"):
                    groups = L.group_melds_vertical(slots, arr, min_size=3)
                    order = list(reversed(exp)) if side == "left" else exp
                else:
                    raw_groups = L.group_melds(slots, min_size=3)
                    groups = []
                    for g in raw_groups:
                        for j in range(0, len(g), 3):
                            if j + 3 <= len(g):
                                groups.append(g[j:j + 3])
                    order = exp
                if len(groups) != len(order) or any(len(g) != 3 for g in groups):
                    stats[f"{side}_shape"] += 1
                    continue
                for g, m in zip(groups, order):
                    want = canon(m["tiles"][0])
                    if canon(m["tiles"][1]) != want or canon(m["tiles"][2]) != want:
                        # 顺子：按候选字形分别给标签
                        pass
                    for b, w in zip(g, m["tiles"]):
                        x0, y0, x1, y1 = b
                        crop = arr[y0:y1, x0:x1]
                        for rot in (0, 90, 180, 270):
                            im = Image.fromarray(crop).rotate(rot, expand=True)
                            q = np.asarray(im.resize((48, 64), Image.BILINEAR), dtype=np.uint8)
                            X.append(q); y.append(CLS.get(canon(w), 0))
                            names.append(f"meld_extra:{side}:{i}:meld:{want}:r{rot}")
                    stats[f"{side}_meld"] += 1
                    stats[f"{side}_tile"] += 1
        print(comp_fn, dict(stats), flush=True)
    Xa = np.stack(X) if X else np.zeros((0, 64, 48, 3), np.uint8)
    np.savez_compressed(a.out, X=Xa, y=np.asarray(y, np.int64),
                        names=np.asarray(names), classes=np.asarray(CLASSES))
    print("saved", a.out, Xa.shape, dict(Counter(CLASSES[int(v)] for v in y)))


if __name__ == "__main__":
    main()
