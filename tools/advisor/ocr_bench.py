#!/usr/bin/env python3
"""牌桌 OCR 字段基准：对比 compare_live 的显示帧与牌谱决策状态。

使用办法：
  python3 -m tools.advisor.ocr_bench --compare compare.json --paipu p.json --me 1 --raw-dir DIR --out out.json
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
from tools.advisor.ocr.tiles import canon as base
from tools.advisor.recognize import Recognizer


def _tiles(m):
    out = []
    for t in m:
        ts = t["tiles"] if isinstance(t, dict) else t
        out.extend(base(x) if isinstance(x, str) else base(x.get("tile", "")) for x in ts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", required=True)
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--me", type=int, required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tile-model", default=None)
    ap.add_argument("--model", default=None, help="手牌/主分类器；不传用 Recognizer 默认")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    doc = P.load(a.paipu, a.me, None).result()
    decs = doc["decisions"]
    comp = json.loads(Path(a.compare).read_text())
    rec = Recognizer(model=a.model, tile_model=a.tile_model)
    raw = Path(a.raw_dir)
    totals = Counter()
    rows = []
    for row in comp["rows"][:a.limit] if a.limit else comp["rows"]:
        fr = row.get("frame")
        if not fr:
            continue
        i = row["i"]
        st = decs[i]["state"]
        img = raw / "frames" / fr
        if not img.exists():
            img = raw / fr
        arr = np.asarray(L.norm_image(Image.open(img).convert("RGB")))
        got = rec.recognize(arr)
        # hand: multiset base
        th = [base(x) for x in st["hand"]]
        gh = [base(x) for x in got["hand"]]
        hand_ok = Counter(th) == Counter(gh)
        hand_len_ok = len(th) == len(gh)
        hand_pos = None
        # truth hand may be shuffled? use sorted for positional
        if hand_len_ok:
            hand_pos = sorted(th) == sorted(gh)
        # rivers (state truth order is relative seat 0..3, same as live Tracker)
        rv_cnt = {}; rv_tiles_ok = 0; rv_tiles_n = 0
        sides = ("self", "right", "top", "left")
        for k in range(4):
            exp = [base(r["tile"]) for r in st["rivers"][k]]
            g = [base(x) for x in got["rivers"][sides[k]]]
            rv_cnt[k] = (len(exp) == len(g))
            if len(exp) == len(g):
                rv_tiles_n += len(exp)
                rv_tiles_ok += sum(x == y for x, y in zip(exp, g))
        meld_ok = True; meld_deets = {}
        for k in range(4):
            exp = Counter(_tiles(st["melds"][k]))
            side = ("self", "right", "top", "left")[k]
            g = Counter(_tiles(got["melds"][side]))
            meld_deets[side] = (exp == g, dict(exp), dict(g))
            meld_ok &= (exp == g)
        dora_exp = [base(x) for x in st.get("dora", [])]
        dora_got = [base(x) for x in got.get("dora_indicators", [])]
        dora_ok = dora_exp == dora_got
        sc_exp = st.get("scores")
        sc_got = got.get("scores")
        sc_ok = sc_exp == sc_got
        # truth score order? paipu state scores list [self,right,top,left]
        wall_exp = st.get("wall_left")
        wall_got = got.get("round", {}).get("wall_left")
        wall_ok = wall_exp == wall_got
        ky_exp = st.get("kyoku"); ky_got = got.get("round", {}).get("kyoku")
        ky_ok = ky_exp == ky_got
        jk_exp = st.get("jikaze"); jk_got = got.get("round", {}).get("jikaze")
        jk_ok = jk_exp == jk_got
        totals["n"] += 1
        for name, ok in (("hand", hand_ok), ("hand_len", hand_len_ok), ("river_cnt", all(rv_cnt.values())),
                         ("meld", meld_ok), ("dora", dora_ok), ("scores", sc_ok),
                         ("wall", wall_ok), ("kyoku", ky_ok), ("jikaze", jk_ok)):
            totals[name + "_ok"] += bool(ok)
        totals["river_tiles_ok"] += rv_tiles_ok; totals["river_tiles_n"] += rv_tiles_n
        rows.append(dict(i=i, frame=fr, t=row.get("t"), kind=row.get("kind"),
                         hand_ok=hand_ok, hand_len_ok=hand_len_ok,
                         th=th, gh=gh, rv_cnt=rv_cnt,
                         river_ok=all(rv_cnt.values()), river_tiles_ok=rv_tiles_ok, river_tiles_n=rv_tiles_n,
                         river_truth={("self", "right", "top", "left")[k]: [base(r["tile"]) for r in st["rivers"][k]] for k in range(4)},
                         river_got=got["rivers"],
                         meld_ok=meld_ok, meld_deets=meld_deets,
                         dora_ok=dora_ok, dora_exp=dora_exp, dora_got=dora_got,
                         scores_ok=sc_ok, scores_exp=sc_exp, scores_got=sc_got,
                         wall_ok=wall_ok, wall_exp=wall_exp, wall_got=wall_got,
                         kyoku_ok=ky_ok, jikaze_ok=jk_ok))
    n = max(1, totals["n"])
    summary = {k: round(v / n, 4) for k, v in totals.items() if k.endswith("_ok") and k not in ("river_tiles_ok",)}
    summary["river_tile"] = round(totals["river_tiles_ok"] / max(1, totals["river_tiles_n"]), 4)
    summary["n"] = totals["n"]
    out = dict(summary=summary, totals=dict(totals), rows=rows)
    text = json.dumps(out, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    # print mismatch frames compactly
    for r in rows:
        bad = [k for k in ("hand_ok", "river_ok", "meld_ok", "dora_ok", "scores_ok", "wall_ok", "kyoku_ok", "jikaze_ok") if not r.get(k)]
        if bad:
            print(r["i"], r["frame"], "BAD", ",".join(bad))


if __name__ == "__main__":
    main()
