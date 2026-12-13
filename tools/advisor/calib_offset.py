#!/usr/bin/env python3
"""用「决策前帧的手牌槽位数」校准 雀魂牌谱 passed 与录屏壁钟的偏移。

用法:
  python3 -m tools.advisor.calib_offset <paipu.json> --session <dir> [--me N]
  # 输出最优 offset（秒，加到 abs_t 上），供 pipeline --offset 使用
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import paipu
from .ocr.slots import find_slots


def load_frames(session: Path):
    frames = []
    for p in sorted((session / "frames").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        frames.append((float(d["ts"]), p.with_suffix(".jpg")))
    frames.sort()
    return frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paipu")
    ap.add_argument("--session", required=True)
    ap.add_argument("--me", type=int, default=0)
    ap.add_argument("--sample", type=int, default=14)
    ap.add_argument("--grid", default="-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6,-5,-4,-3,-2,-1,0,1")
    args = ap.parse_args(argv)

    pp = paipu.load(args.paipu, args.me)
    dec = [d for d in pp.result()["decisions"] if d["kind"] == "dahai"]
    frames = load_frames(Path(args.session))
    if not frames or not dec:
        print("no frames or decisions")
        return 1
    ts = [x[0] for x in frames]
    picks = dec[:: max(1, len(dec) // args.sample)][: args.sample]
    best = (-1, None)
    for off_s in args.grid.split(","):
        off = float(off_s)
        hit = tot = 0
        for d in picks:
            i = bisect.bisect_right(ts, d["abs_t"] + off - 0.4) - 1
            if i < 0:
                continue
            tot += 1
            img = np.asarray(Image.open(frames[i][1]).convert("RGB"))
            n = len(d["state"]["hand"])
            if len(find_slots(img, n)) == n:
                hit += 1
        print(f"offset {off:+.1f}: {hit}/{tot}")
        if hit > best[0]:
            best = (hit, off)
    print(f"BEST offset {best[1]:+.1f} ({best[0]} hits)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
