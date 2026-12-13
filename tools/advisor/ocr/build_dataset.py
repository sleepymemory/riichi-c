"""从 session 的自动标注帧构建手牌 OCR 数据集。

每张帧 sidecar（frames/*.json）里：
  auto.hand  = 该决策时刻的手牌（字符串列表，13 或 14 张；赤五记为 5mr/5pr/5sr）
  action     = 自己打出的牌
标签顺序 = 雀魂自动理牌顺序（m1..m9, p1..p9, s1..s9, 东南西北白发中，
赤五排在对应数字位置）；摸到的牌单独摆在最右，所以 14 张时 = sorted(13 张) + [打出的牌]。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DATA = Path(__file__).resolve().parents[1] / "data" / "ocr"

from .slots import crop, find_slots, load_rgb

SUITS = "mps"
HONORS = ["E", "S", "W", "N", "P", "F", "C"]
CLASSES = [f"{n}{s}" for s in SUITS for n in range(1, 10)] + HONORS
ALIAS = {"0m": "5m", "0p": "5p", "0s": "5s", "5mr": "5m", "5pr": "5p", "5sr": "5s"}
CLS = {c: i for i, c in enumerate(CLASSES)}


def canon(t: str) -> str:
    return ALIAS.get(t, t)


def key(t: str):
    c = canon(t)
    if len(c) >= 2 and c[1] in SUITS:
        return (SUITS.index(c[1]), int(c[0]), 0)
    return (3, HONORS.index(c), 0)


def build(session: Path, out: Path, debug: str | None, limit: int = 0, check: bool = False) -> None:
    frames = session / "frames"
    X, Y, names = [], [], []
    made = 0
    for jp in sorted(frames.glob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        auto = d.get("auto") or {}
        hand = [canon(t) for t in (auto.get("hand") or []) if canon(t) in CLS]
        action = canon(d.get("action") or "")
        if len(hand) not in (13, 14) or action not in CLS:
            continue
        img = load_rgb(frames / f"{jp.stem}.jpg")
        slots = find_slots(img, n_expected=len(hand))
        if len(slots) != len(hand):
            continue
        if check:
            try:
                import torch
                from .train import Net
                _ck = torch.load(DATA / "hand_cnn.pt", map_location="cpu")
                _net = Net(len(_ck["classes"])); _net.load_state_dict(_ck["state"]); _net.eval()
                _x = torch.from_numpy(np.stack([crop(img, s) for s in slots]).astype(np.float32) / 255).permute(0, 3, 1, 2)
                with torch.no_grad():
                    _pr = [_ck["classes"][i] for i in _net(_x).argmax(1).tolist()]
                if action not in _pr:
                    continue
            except Exception:
                pass
        labels = sorted(hand, key=key)
        if len(hand) == 14:
            rest = list(hand)
            rest.remove(action)
            ys = [s[1] for s in slots]
            med = sorted(ys)[len(ys) // 2]
            if slots[0][1] < med - 25:
                labels = [action] + sorted(rest, key=key)
            elif slots[-1][1] < med - 25:
                labels = sorted(rest, key=key) + [action]
            else:
                labels = sorted(rest, key=key) + [action]
        for slot, t in zip(slots, labels):
            X.append(crop(img, slot))
            Y.append(CLS[t])
            names.append(f"{jp.stem}:{t}")
        if debug and made == 0 and len(hand) == 14:
            dbg = Image.fromarray(img.copy())
            dr = ImageDraw.Draw(dbg)
            for slot, t in zip(slots, labels):
                dr.rectangle(slot, outline=(255, 0, 0), width=3)
                dr.text((slot[0] + 4, slot[1] - 18), t, fill=(255, 255, 0))
            dbg.save(debug)
        made += 1
        if limit and made >= limit:
            break
    X = np.stack(X).astype(np.uint8) if X else np.zeros((0, 64, 48, 3), np.uint8)
    y = np.asarray(Y, np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, names=np.asarray(names))
    print(f"frames={made} crops={len(y)} classes_used={len(set(y.tolist()))} -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="用旧模型过滤：必须能读到 action 牌")
    a = ap.parse_args()
    build(Path(a.session), Path(a.out), a.debug, a.limit, a.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
