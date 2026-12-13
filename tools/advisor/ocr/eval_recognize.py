"""对 session 里的帧跑识别，逐字段和牌谱真值比对，输出指标与失败调试图。

真值来源：用「局数 + 余牌 + 四家点数 + 四家牌河长度」在 ±35s 内找唯一牌谱快照
（与 expand_dataset 同一套对齐规则）。这样不依赖 sidecar auto，也不受录屏冻结帧
影响——冻结帧画面本身就停留在那个旧状态，真值也随之对上。

指标：
  hand   单张准确率（多重集按 34 类）、全对率、按位置准确率
  rivers 逐张准确率（按各家显示顺序）、整条河全对率
  scores 四家点数全对率、逐座位准确率
  round  局数/余牌准确率
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.advisor.ocr import layout as L
from tools.advisor.ocr import paipu_state
from tools.advisor.ocr.tiles import sort_key
from tools.advisor.recognize import Recognizer

SIDE = {"self": 0, "right": 1, "top": 2, "left": 3}
BASE = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}


def canon(t):
    return BASE.get(t, t)


def multiset(tiles):
    return Counter(canon(t) for t in tiles if t)


def build_index(snaps):
    out = []
    for s in snaps:
        st = s["state"]
        h = st.get("river_holes") or [[], [], [], []]
        rc = tuple(len(st["rivers"][i]) - len(h[i]) for i in range(4))
        vis = []
        for i in range(4):
            hs = set(h[i])
            vis.append([r["tile"] for j, r in enumerate(st["rivers"][i]) if j not in hs])
        out.append({"abs_t": s["abs_t"], "kyoku": st["kyoku"], "wall": st["wall_left"],
                    "scores": list(st["scores"]), "rc": rc, "vis": vis,
                    "hand": list(st["hand"])})
    return out


def find_truth(idx, ts, kyoku, wall, scores, rc, win=35.0):
    cands = [c for c in idx
             if c["kyoku"] == kyoku and c["wall"] == wall
             and c["scores"] == list(scores) and c["rc"] == tuple(rc)
             and abs(c["abs_t"] - ts) <= win]
    if not cands:
        return None, "no_state"
    hands = {tuple(c["hand"]) for c in cands}
    rvs = {tuple(tuple(x) for x in c["vis"]) for c in cands}
    if len(hands) != 1 or len(rvs) != 1:
        return None, "ambiguous"
    return cands[0], "ok"


def debug_hand(im: Image.Image, slots, pred, truth, path: Path):
    strip = L.norm_image(im).convert("RGB")
    boxes = [b for b, _ in slots]
    if not boxes:
        return
    x0, y0 = boxes[0][0], boxes[0][1]
    x1, y1 = boxes[-1][2], boxes[-1][3]
    crop = strip.crop((max(0, x0 - 10), max(0, y0 - 44), x1 + 10, y1 + 10))
    d = ImageDraw.Draw(crop)
    for i, b in enumerate(boxes):
        cx = b[0] - x0 + 10
        cx = max(0, cx)
        d.text((cx + 6, 0), pred[i] if i < len(pred) else "?", fill=(255, 90, 90))
        d.text((cx + 6, 20), truth[i] if i < len(truth) else "-", fill=(90, 255, 90))
        d.rectangle([b[0] - (x0 - 10), b[1] - (y0 - 44), b[2] - (x0 - 10), b[3] - (y0 - 44)],
                    outline=(255, 0, 0))
    crop.save(path)


def debug_rivers(im: Image.Image, r, truth, path: Path):
    arr = np.asarray(L.norm_image(im).convert("RGB"))
    parts = []
    for side in ("self", "right", "top", "left"):
        idx = SIDE[side]
        boxes = L.river_tiles(arr, side)
        if not boxes:
            continue
        x0 = max(0, min(b[0] for b in boxes) - 5)
        y0 = max(0, min(b[1] for b in boxes) - 22)
        x1 = min(arr.shape[1], max(b[2] for b in boxes) + 5)
        y1 = min(arr.shape[0], max(b[3] for b in boxes) + 5)
        crop = Image.fromarray(arr[y0:y1, x0:x1].copy())
        d = ImageDraw.Draw(crop)
        for i, b in enumerate(boxes):
            cx = b[0] - x0 + 2
            d.text((cx, 0), r["rivers"][side][i] if i < len(r["rivers"][side]) else "?", fill=(255, 60, 60))
            d.text((cx, 12), truth[idx][i] if i < len(truth[idx]) else "-", fill=(60, 255, 60))
        parts.append((side, crop))
    if not parts:
        return
    w = max(p.size[0] for _, p in parts)
    h = sum(p.size[1] + 18 for _, p in parts)
    out = Image.new("RGB", (w, h), (20, 20, 30))
    d = ImageDraw.Draw(out)
    y = 0
    for side, p in parts:
        d.text((2, y), side, fill=(255, 255, 0))
        out.paste(p, (0, y + 16))
        y += p.size[1] + 18
    out.save(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="识别器评测")
    ap.add_argument("--session", default="tools/advisor/data/ms-2026-12-13-1218")
    ap.add_argument("--paipu", default="tools/advisor/data/paipu/game1.json")
    ap.add_argument("--seat", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="tools/advisor/data/ocr/eval")
    ap.add_argument("--model", default=None)
    ap.add_argument("--debug-max", type=int, default=12)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    sess = Path(args.session)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    snaps = paipu_state.snapshots(args.paipu, args.seat, None)
    idxs = build_index(snaps)

    rec = Recognizer(args.model)
    from tools.advisor.ocr.expand_dataset import load_session
    frames = load_session(sess)
    if args.stride > 1:
        frames = frames[:: args.stride]
    if args.limit:
        frames = frames[: args.limit]

    hand_tiles_ok = hand_tiles_tot = 0
    hand_all_ok = hand_frames = 0
    pos_ok = pos_tot = 0
    riv_ok = riv_tot = 0
    riv_side_all = 0
    riv_sides = 0
    sc_frame_ok = sc_frames = 0
    sc_seat_ok = sc_seat_tot = 0
    round_ok = round_tot = 0
    stat = Counter()
    bad = []
    dbg = 0

    for name, ts, imgp in frames:
        im = Image.open(imgp)
        rgb = np.asarray(L.norm_image(im.convert("RGB")))
        r = rec.recognize(rgb)
        rd = r["round"]
        if rd.get("kyoku") is None or rd.get("wall_left") is None:
            stat["no_table"] += 1
            continue
        ps = r["scores"]
        if not ps or any(x is None for x in ps):
            stat["no_scores"] += 1
            continue
        rc = tuple(len(r["rivers"][s]) for s in ("self", "right", "top", "left"))
        tr, why = find_truth(idxs, ts, rd["kyoku"], rd["wall_left"], ps, rc)
        if tr is None:
            stat[why] += 1
            continue
        stat["ok"] += 1

        # hand
        ph = r["hand"]
        if ph:
            truth_hand = sorted(tr["hand"], key=sort_key)
            c1, c2 = multiset(ph), multiset(truth_hand)
            ov = sum(min(c1[k], c2[k]) for k in c1)
            hand_tiles_ok += ov
            hand_tiles_tot += len(ph)
            hand_frames += 1
            hand_all_ok += int(c1 == c2)
            for a, b in zip(ph, truth_hand):
                pos_tot += 1
                pos_ok += int(canon(a) == canon(b))
        else:
            stat["no_hand"] += 1

        # rivers
        riv_bad_sides = []
        for side, i in SIDE.items():
            pr = r["rivers"][side]
            tr_r = tr["vis"][i]
            riv_sides += 1
            riv_tot += len(pr)
            k = sum(int(canon(a) == canon(b)) for a, b in zip(pr, tr_r))
            riv_ok += k
            exp = [canon(x) for x in pr]
            got = [canon(x) for x in tr_r]
            if exp == got:
                riv_side_all += 1
            else:
                riv_bad_sides.append(side)

        # scores
        sc_frames += 1
        sc_seat_tot += 4
        sc_frame_ok += int(list(ps) == tr["scores"])
        sc_seat_ok += sum(int(a == b) for a, b in zip(ps, tr["scores"]))

        # round
        round_tot += 1
        round_ok += int(rd["kyoku"] == tr["kyoku"] and rd["wall_left"] == tr["wall"])

        hand_bad = ph and multiset(ph) != multiset(sorted(tr["hand"], key=sort_key))
        if (hand_bad or riv_bad_sides or list(ps) != tr["scores"]) and dbg < args.debug_max:
            if hand_bad:
                slots = L.hand_slots(rgb)
                debug_hand(im, slots, ph, sorted(tr["hand"], key=sort_key),
                           out / f"{name}_hand.png")
            if riv_bad_sides:
                debug_rivers(im, r, tr["vis"], out / f"{name}_river.png")
            dbg += 1
            bad.append({"frame": name, "hand_pred": ph, "hand_truth": sorted(tr["hand"], key=sort_key),
                        "river_bad": riv_bad_sides, "scores_pred": ps, "scores_truth": tr["scores"]})
        if stat["ok"] % 100 == 0:
            print(f"  [{stat['ok']}] hand={hand_tiles_ok}/{hand_tiles_tot} rivers={riv_ok}/{riv_tot}",
                  flush=True)

    res = {
        "n_frames": sum(stat.values()),
        "verified": stat["ok"],
        "skipped": {k: v for k, v in stat.items() if k not in ("ok",)},
        "hand": {
            "tile_acc": round(hand_tiles_ok / max(1, hand_tiles_tot), 4),
            "all_acc": round(hand_all_ok / max(1, hand_frames), 4),
            "pos_acc": round(pos_ok / max(1, pos_tot), 4),
            "frames": hand_frames,
        },
        "rivers": {
            "tile_acc": round(riv_ok / max(1, riv_tot), 4),
            "side_all_acc": round(riv_side_all / max(1, riv_sides), 4),
            "tiles": riv_tot,
        },
        "scores": {
            "frame_acc": round(sc_frame_ok / max(1, sc_frames), 4),
            "seat_acc": round(sc_seat_ok / max(1, sc_seat_tot), 4),
        },
        "round": {"acc": round(round_ok / max(1, round_tot), 4)},
        "bad_frames": bad[:20],
    }
    (out / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
