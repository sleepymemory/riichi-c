"""用牌谱状态给整局截图打标签，扩 hand/river 训练集。

思路：每张截图先做「可观测的桌面读数」——局数、余牌、四家点数、四家牌河长度、
自家手牌槽位数、自家副露数；再在牌谱快照里找 ±WINDOW 秒内这些读数完全一致、
且唯一的状态；一致才把该状态手牌/牌河当监督标签。

这样不需要知道全局 offset 也能打标签（offset 只影响搜索窗口，不影响正确性）。

输出：
  data/ocr/hand_v1.npz   (X: N,64,48,3  uint8, y: N, names: N)
  data/ocr/river_v1.npz  同上（牌河小牌，已旋转到正立）
  data/ocr/labels_v1.json  每帧的 frame/ts/kyoku/wall/scores/hand/rivers，供评测复用
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor.ocr import layout as L
from tools.advisor.ocr import paipu_state
from tools.advisor.ocr.glyphs import GlyphOCR
from tools.advisor.ocr.tiles import sort_key

WINDOW = 30.0
ROT = {"self": 0, "right": 270, "top": 180, "left": 90}


def load_session(sess: Path):
    frames = []
    for meta in sorted((sess / "frames").glob("*.json")):
        try:
            d = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            continue
        img = sess / "frames" / (meta.stem + ".jpg")
        if not img.exists():
            img = sess / "frames" / (meta.stem + ".png")
        if not img.exists():
            continue
        frames.append((meta.stem, float(d.get("ts", 0)), img))
    frames.sort(key=lambda x: x[1])
    return frames


def state_key(st: dict):
    holes = st.get("river_holes") or [[], [], [], []]
    rc = [len(st["rivers"][i]) - len(holes[i]) for i in range(4)]
    return (st["kyoku"], st["wall_left"], tuple(st["scores"]), tuple(rc))


def visible_rivers(st: dict):
    holes = st.get("river_holes") or [[], [], [], []]
    out = []
    for i in range(4):
        hs = set(holes[i])
        out.append([r["tile"] for j, r in enumerate(st["rivers"][i]) if j not in hs])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="牌谱对齐打标签扩数据")
    ap.add_argument("--session", required=True)
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--seat", type=int, default=3)
    ap.add_argument("--start-time", type=float, default=None)
    ap.add_argument("--window", type=float, default=WINDOW)
    ap.add_argument("--out-dir", default="tools/advisor/data/ocr")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--min-crops", type=int, default=1)
    args = ap.parse_args(argv)

    sess = Path(args.session)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    snaps = paipu_state.snapshots(args.paipu, args.seat, args.start_time)
    start = float(snaps[0]["abs_t"]) - float(snaps[0]["t"])
    print(f"snapshots={len(snaps)} start={start:.3f} t0={snaps[0]['t']:.2f} tN={snaps[-1]['t']:.2f}")

    frames = load_session(sess)
    print(f"frames={len(frames)}")
    if args.limit:
        frames = frames[: args.limit]
    if args.stride > 1:
        frames = frames[:: args.stride]

    ocr = GlyphOCR()
    # 预计算快照签名
    sig = []
    for s in snaps:
        st = s["state"]
        sig.append((s, state_key(st), visible_rivers(st), st["hand"]))

    Xh, yh, nh = [], [], []
    Xr, yr, nr = [], [], []
    labels = {}
    stat = Counter()
    for fi, (name, ts, imgp) in enumerate(frames):
        try:
            rgb = np.asarray(L.norm_image(Image.open(imgp).convert("RGB")))
        except Exception:
            stat["bad_image"] += 1
            continue
        info = ocr.read_all(rgb)
        if info.get("kyoku") is None or info.get("wall_left") is None:
            stat["no_table"] += 1
            continue
        if any(x is None for x in info.get("scores") or [None] * 4):
            stat["no_scores"] += 1
            continue
        slots = L.hand_slots(rgb)
        rivers = {side: L.river_tiles(rgb, side) for side in ("self", "right", "top", "left")}
        if not slots:
            stat["no_hand"] += 1
            continue
        rc = tuple(len(v) for v in rivers.values())
        key = (info["kyoku"], info["wall_left"], tuple(info["scores"]), rc)
        cands = [c for c in sig if c[1] == key and abs(c[0]["abs_t"] - ts) <= args.window]
        if not cands:
            stat["no_state"] += 1
            continue
        # 去重：所有候选必须给出完全一致的手牌/牌河/副露
        hands = {tuple(c[3]) for c in cands}
        rvs = {tuple(tuple(r) for r in c[2]) for c in cands}
        melds = {len(c[0]["state"]["melds"][0]) for c in cands}
        if len(hands) != 1 or len(rvs) != 1 or len(melds) != 1:
            stat["ambiguous"] += 1
            continue
        st = cands[0][0]["state"]
        hand = list(st["hand"])
        if len(hand) != len(slots):
            stat["hand_slot_mismatch"] += 1
            continue
        # 摸牌槽位：优先用 raised 标记，否则 x≈1995 附近
        raised_idx = [i for i, s in enumerate(slots) if s[1]]
        if not raised_idx:
            for i, s in enumerate(slots):
                if s[0][0] >= 1990 and i >= len(slots) - 1:
                    raised_idx = [i]
        labels_hand = None
        if raised_idx and len(slots) == len(hand) and len(hand) % 3 == 2:
            # 状态含摸牌：前 13 张是排序后的 13 张，最后是摸牌
            draw_i = raised_idx[-1]
            ci = snaps.index(cands[0][0])
            prev = None
            if ci > 0 and snaps[ci - 1]["state"]["kyoku"] == st["kyoku"]:
                ph = snaps[ci - 1]["state"]["hand"]
                if len(ph) == len(hand) - 1:
                    prev = ph
            if prev is not None:
                rest = list(hand)
                ok = True
                for t in prev:
                    if t in rest:
                        rest.remove(t)
                    else:
                        ok = False
                        break
                drawn = rest[0] if (ok and len(rest) == 1) else None
                if drawn is not None:
                    base = sorted(prev, key=sort_key)
                    if len(base) == len(slots) - 1:
                        labels_hand = base[:draw_i] + [drawn] + base[draw_i:]
        if labels_hand is None:
            labels_hand = sorted(hand, key=sort_key)
        for (box, _r), lab in zip(slots, labels_hand):
            c = rgb[box[1]:box[3], box[0]:box[2]]
            if c.size == 0:
                continue
            Xh.append(c)
            yh.append(lab)
            nh.append(f"{name}:{lab}")
        # 牌河：长度完全一致才打标签
        all_rv_ok = True
        for side in ("self", "right", "top", "left"):
            if len(rivers[side]) != len(cands[0][2][{"self": 0, "right": 1, "top": 2, "left": 3}[side]]):
                all_rv_ok = False
        if all_rv_ok:
            for side in ("self", "right", "top", "left"):
                idx = {"self": 0, "right": 1, "top": 2, "left": 3}[side]
                truth = cands[0][2][idx]
                for box, lab in zip(rivers[side], truth):
                    c = rgb[box[1]:box[3], box[0]:box[2]]
                    if c.size == 0:
                        continue
                    cc = np.asarray(Image.fromarray(c).rotate(ROT[side], expand=True))
                    Xr.append(cc)
                    yr.append(lab)
                    nr.append(f"{name}:{side}:{lab}")
        else:
            stat["river_len_mismatch"] += 1
        labels[name] = {
            "ts": ts, "state_abs": cands[0][0]["abs_t"],
            "delta": round(cands[0][0]["abs_t"] - ts, 3),
            "kyoku": info["kyoku"], "wall": info["wall_left"],
            "scores": info["scores"], "hand": labels_hand,
            "rivers": {k: v for k, v in rivers.items()},
            "truth": {"hand": hand, "rivers": visible_rivers(st), "scores": st["scores"]},
        }
        stat["ok"] += 1
        if (fi + 1) % 50 == 0:
            print(f"[{fi+1}/{len(frames)}] hand={len(Xh)} river={len(Xr)} {dict(stat)}", flush=True)

    if Xh:
        X = np.stack([np.asarray(Image.fromarray(c).resize((48, 64))) for c in Xh])
        np.savez_compressed(out / "hand_v1.npz", X=X, y=np.array(yh), names=np.array(nh))
    if Xr:
        X = np.stack([np.asarray(Image.fromarray(c).resize((48, 64))) for c in Xr])
        np.savez_compressed(out / "river_v1.npz", X=X, y=np.array(yr), names=np.array(nr))
    def _d(o):
        try:
            return int(o)
        except Exception:
            return str(o)
    (out / "labels_v1.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1, default=_d), encoding="utf-8")
    print(f"done hand_crops={len(Xh)} river_crops={len(Xr)} frames={len(labels)} {dict(stat)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
