"""用「手牌槽位数 == 决策前手牌数」这个可观测信号，标定录像相对牌谱的偏移。

对每个候选 offset：把每个自家决策匹配到帧，检测手牌槽位数，
命中（槽位数 == 决策时手牌数）的比例越高越好。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor import paipu
from tools.advisor.ocr.slots import find_slots


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("paipu")
    ap.add_argument("--session", required=True)
    ap.add_argument("--me", type=int, required=True)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--lo", type=float, default=-30)
    ap.add_argument("--hi", type=float, default=5)
    ap.add_argument("--limit", type=int, default=15)
    a = ap.parse_args(argv[1:])

    pp = paipu.load(a.paipu, a.me, a.start)
    dec = [(d["abs_t"], len(d["state"]["hand"]))
           for d in pp.result()["decisions"]
           if d["kind"] == "dahai" and d["seat"] == a.me]
    dec = [d for d in dec if d[1] >= 13][:a.limit]
    frames = []
    for p in sorted(Path(a.session, "frames").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        frames.append((float(d["ts"]), p.with_suffix(".jpg")))
    start = a.start or float(pp.head.get("start_time") or 0)
    results = []
    for off in np.arange(a.lo, a.hi + 1e-9, a.step):
        hit = 0
        for t, n in dec:
            ts = t + off
            cand = [f for f in frames if f[0] <= ts]
            if not cand:
                continue
            img = np.asarray(Image.open(cand[-1][1]).convert("RGB"))
            slots = find_slots(img, n)
            if len(slots) == n:
                hit += 1
        results.append((hit, float(off)))
    results.sort(reverse=True)
    for hit, off in results[:8]:
        print(f"offset {off:+.1f}  hit {hit}/{len(dec)}")
    print("best", results[0])


if __name__ == "__main__":
    main(sys.argv)
