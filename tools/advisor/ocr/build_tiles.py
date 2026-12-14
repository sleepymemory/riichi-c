"""从已对齐的录屏帧里切牌河/副露的牌面，标签来自牌谱快照。

用法：
  PYTHONPATH=. python3 -m tools.advisor.ocr.build_tiles --config config_v5.json \
      --out data/ocr/tiles_v1.npz --stride 3

只保留「手牌 OCR 与快照一致」的帧，保证时间轴没对错。
"""
from __future__ import annotations

import argparse
import bisect
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor.ocr import layout as L
from tools.advisor.ocr.build_verified import load_game
from tools.advisor.ocr.labels import CLASSES, CLS, canon, fold
from tools.advisor.recognize import Recognizer, RED_NAMES

SIDE_ORDER = ("self", "right", "top", "left")
SIDE_IDX = {"self": 0, "right": 1, "top": 2, "left": 3}
ROT = {"self": 0, "right": 90, "top": 180, "left": 270}
BASE = Path("tools/advisor")


def load_frames(session: Path, stride: int):
    out = []
    for j in sorted((session / "frames").glob("*.json")):
        try:
            d = json.loads(j.read_text())
        except Exception:
            continue
        img = j.with_suffix(".jpg")
        if img.exists():
            out.append((float(d["ts"]), img))
    return out[::max(1, stride)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tools/advisor/data/ocr/config_v5.json")
    ap.add_argument("--out", default="tools/advisor/data/ocr/tiles_v1.npz")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--min-hand-conf", type=float, default=0.9)
    ap.add_argument("--holdout", default="", help="写进 names 前缀，方便按局切分")
    ap.add_argument("--model", default="tools/advisor/data/ocr/hand_cnn_v6.pt")
    a = ap.parse_args(argv)

    rec = Recognizer(a.model)
    cfg = json.loads(Path(a.config).read_text())
    X, y, names = [], [], []
    stats = Counter()
    for ent in cfg:
        tag = ent.get("tag") or Path(ent["paipu"]).stem
        g = load_game(ent["paipu"], ent["me"])
        snaps, ab = g["snaps"], g["ab"]
        for ts, img_path in load_frames(Path(ent["session"]), a.stride):
            i = bisect.bisect_left(ab, ts + ent["offset"]) - 1
            if i < 0:
                stats["no_snap"] += 1
                continue
            st = snaps[i]["state"]
            arr = np.asarray(L.norm_image(Image.open(img_path).convert("RGB")))
            hand, drawn, hconf = rec._read_hand(arr)
            if Counter(map(fold, hand)) != Counter(map(fold, [canon(t) for t in st["hand"]])):
                stats["hand_mismatch"] += 1
                continue
            if hconf < a.min_hand_conf:
                stats["hand_lowconf"] += 1
                continue
            # ---- 牌河 ----
            for side in SIDE_ORDER:
                exp = [canon(r["tile"]) for r in st["rivers"][SIDE_IDX[side]]]
                slots = L.river_slots(arr, side)
                if len(slots) != len(exp):
                    stats[f"river_{side}_cnt"] += 1
                    continue
                for k, (s, want) in enumerate(zip(slots, exp)):
                    x0, y0, x1, y1 = s
                    if x1 - x0 < 20 or y1 - y0 < 20:
                        continue
                    crop = Image.fromarray(arr[y0:y1, x0:x1]).resize((48, 64))
                    X.append(np.asarray(crop, dtype=np.uint8))
                    y.append(CLS.get(want, 0))
                    names.append(f"{tag}:{side}:{i}:{k}")
                    stats[f"river_{side}_ok"] += 1
            # ---- 副露 ----
            for side in SIDE_ORDER:
                exp_melds = st["melds"][SIDE_IDX[side]]
                if not exp_melds:
                    continue
                boxes = L.meld_slots(arr, side)
                groups = L.group_melds([tuple(int(v) for v in b[:4]) for b in boxes])
                if len(groups) != len(exp_melds):
                    stats[f"meld_{side}_cnt"] += 1
                    continue
                for grp, m in zip(groups, exp_melds):
                    if len(grp) != len(m["tiles"]):
                        stats[f"meld_{side}_len"] += 1
                        continue
                    for b, want in zip(grp, m["tiles"]):
                        x0, y0, x1, y1 = [int(v) for v in b[:4]]
                        crop = Image.fromarray(arr[y0:y1, x0:x1])
                        if crop.width > crop.height * 1.15:
                            crop = crop.rotate(90, expand=True)
                        crop = crop.resize((48, 64))
                        X.append(np.asarray(crop, dtype=np.uint8))
                        y.append(CLS.get(canon(want), 0))
                        names.append(f"{tag}:{side}:meld:{i}")
                        stats[f"meld_{side}_tile"] += 1
        print(tag, dict(stats), flush=True)

    Xa = np.stack(X) if X else np.zeros((0, 64, 48, 3), np.uint8)
    ya = np.asarray(y, np.int64)
    np.savez_compressed(a.out, X=Xa, y=ya, names=np.asarray(names), classes=np.asarray(CLASSES))
    print("saved", a.out, Xa.shape, "classes", len(set(ya.tolist())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
