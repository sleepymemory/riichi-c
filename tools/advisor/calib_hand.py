#!/usr/bin/env python3
"""用手牌「多重集重合度」校准 offset（比槽位数更稳）。

对每个候选 offset：
  - 取若干 dahai 决策，找决策前的帧；
  - 用 v1 OCR 识别 13/14 张牌，与牌谱 auto.hand 比较多重集重合度
    overlap = sum(min(count_pred[t], count_hand[t])) / len(hand)
  - 平均 overlap 最高的 offset 即对齐最好的。

用法:
  python3 -m tools.advisor.calib_hand <paipu.json> --session <dir> --me N [--model path]
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import paipu
from .ocr.slots import crop, find_slots
from .ocr.train import Net
from .ocr.build_dataset import canon, CLS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paipu")
    ap.add_argument("--session", required=True)
    ap.add_argument("--me", type=int, default=0)
    ap.add_argument("--model", default="tools/advisor/data/ocr/hand_cnn.pt")
    ap.add_argument("--sample", type=int, default=12)
    ap.add_argument("--grid", default="-16,-14,-12,-10,-8,-6,-5,-4,-3,-2,-1,0,1,2")
    a = ap.parse_args(argv)

    pp = paipu.load(a.paipu, a.me)
    dec = [d for d in pp.result()["decisions"] if d["kind"] == "dahai"]
    frames = sorted((json.loads(p.read_text(encoding="utf-8"))["ts"], p.with_suffix(".jpg"))
                    for p in (Path(a.session) / "frames").glob("*.json"))
    if not frames or not dec:
        print("no frames/decisions")
        return 1
    ts = [f[0] for f in frames]
    ck = torch.load(a.model, map_location="cpu")
    net = Net(len(ck["classes"])); net.load_state_dict(ck["state"]); net.eval()
    picks = dec[:: max(1, len(dec) // a.sample)][: a.sample]
    best = (-1.0, None)
    for off_s in a.grid.split(","):
        off = float(off_s)
        ovs = []
        for d in picks:
            hand = [canon(t) for t in d["state"]["hand"] if canon(t) in CLS]
            i = bisect.bisect_right(ts, d["abs_t"] + off - 0.35) - 1
            if i < 0:
                continue
            img = np.asarray(Image.open(frames[i][1]).convert("RGB"))
            sl = find_slots(img, len(hand))
            if len(sl) != len(hand) or not sl:
                continue
            x = np.stack([crop(img, s) for s in sl]).astype(np.float32) / 255
            with torch.no_grad():
                pr = [ck["classes"][k] for k in net(torch.from_numpy(x).permute(0, 3, 1, 2)).argmax(1).tolist()]
            from collections import Counter
            ch, cp = Counter(hand), Counter(pr)
            ovs.append(sum(min(ch[t], cp.get(t, 0)) for t in ch) / len(hand))
        m = float(np.mean(ovs)) if ovs else 0.0
        print(f"offset {off:+.1f}: overlap {m:.3f} (n={len(ovs)})")
        if m > best[0]:
            best = (m, off)
    print(f"BEST offset {best[1]:+.1f} overlap={best[0]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
