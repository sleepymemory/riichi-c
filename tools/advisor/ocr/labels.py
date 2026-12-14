"""标签工具：牌面规范化、排序、屏幕顺序标签。

对局屏幕顺序（实测 2586x1511）：
  - 13 张：按 CLASSES 顺序排序；
  - 14 张：前 13 张排序，摸到的第 14 张（paipu hand[-1]）画在最右独立槽。
"""
from __future__ import annotations

SUITS = "mps"
HONORS = ["E", "S", "W", "N", "P", "F", "C"]
CLASSES = [f"{n}{s}" for s in SUITS for n in range(1, 10)] + HONORS + ["5mr", "5pr", "5sr"]
ALIAS = {"0m": "5mr", "0p": "5pr", "0s": "5sr"}
# 仅用于比较/门禁的折叠（赤五 → 普通五），不改变标签
CLS = {c: i for i, c in enumerate(CLASSES)}
FOLD = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}

def fold(t):
    return FOLD.get(t, t)


def canon(t: str) -> str:
    return ALIAS.get(t, t)


def sort_key(t: str):
    c = canon(t)
    if len(c) >= 2 and c[1] in SUITS:
        return (SUITS.index(c[1]), int(c[0]), 0)
    return (3, HONORS.index(c), 0)


def screen_labels(hand, drawn_right: bool = True) -> list[str]:
    hand = [canon(t) for t in hand]
    if len(hand) == 13:
        return sorted(hand, key=sort_key)
    if len(hand) == 14:
        if drawn_right:
            return sorted(hand[:-1], key=sort_key) + [hand[-1]]
        return [hand[-1]] + sorted(hand[:-1], key=sort_key)
    raise ValueError(f"只支持 13/14 张，收到 {len(hand)}")
