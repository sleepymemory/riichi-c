"""帧序列 → 状态 →（可选）建议：实时视觉流水线。

设计（2026-12-14）：
- 视觉：截图 → 归一化 2586×1511 → 各区域识别（手牌/牌河/副露/宝牌/分数/局况）
- 时态：牌面只增不减；新一局在「四家牌河同时清空」时重置
- 状态：打包成 bridge.encode_state 可接受的 dict → C 引擎 → 建议

用法：
  # 离线端到端校验（需要牌谱真值）
  PYTHONPATH=. python3 -m tools.advisor.live --session data/sessions/ms2200 \
      --paipu data/paipu/xxx.json --me 1 --offset 12.0 --stride 8

  # 实时
  PYTHONPATH=. python3 -m tools.advisor.live --window "" --interval 0.5 --suggest
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor.ocr import layout as L
from tools.advisor.recognize import Recognizer

SIDES = ("self", "right", "top", "left")
AKA = {"5mr", "5pr", "5sr"}


def base(t: str) -> str:
    return {"5mr": "5m", "5pr": "5p", "5sr": "5s"}.get(t, t)


class Tracker:
    """单局视觉状态机。每帧调用 update()，返回可直接给 encode_state 的 dict。"""

    def __init__(self, hand_model=None, tile_model=None):
        self.rec = Recognizer(hand_model, tile_model=tile_model)
        self.state = None
        self.last_result = None
        self.last_discard_ts = None

    def _blank(self):
        return dict(me=0, bakaze="E", jikaze="E", kyoku=1, honba=0, kyotaku=0,
                    scores=[25000] * 4,
                    hand=[], melds=[[], [], [], []],
                    rivers=[[], [], [], []], dora=[], ura=[], wall_left=70,
                    phase=0, last_tsumo=None, last_discard=None,
                    last_discard_seat=None, riichi=[False] * 4,
                    riichi_accepted=[False] * 4, doras_seen=0)

    # ---------------------------------------------------------------- update
    def update(self, img: np.ndarray) -> dict:
        r = self.rec.recognize(img)
        self.last_result = r
        if not r.get("table"):
            return self.state or self._blank()
        if self.state is None:
            self.state = self._blank()
        st = self.state

        # 手牌：连同副露合计 13/14 张，且连续一致或高置信才采用。
        # 有副露时纯手牌是 10/11、7/8、4/5 张；bridge 按 3 张/副露 计总数。
        hand = sorted(base(t) for t in r["hand"])
        conf = float(r.get("hand_confidence") or 0.0)
        self_melds = r["melds"].get("self") or []
        hand_total = len(hand) + 3 * len(self_melds)
        prev_total = len(st["hand"]) + 3 * len(st["melds"][0])
        self_river_grew = len(r["rivers"].get("self") or []) > len(st["rivers"][0])
        self_meld_grew = len(self_melds) > len(st["melds"][0])
        accept = hand_total in (13, 14)
        # 同一手牌总数下，单帧的牌面误识别先不采纳；连续两帧一致才换手牌。
        # 摸牌/弃牌/副露会改变 hand_total，走事件路径立即确认。
        if accept and hand != st["hand"]:
            if hand_total == prev_total and getattr(self, "_hand_candidate", None) != hand:
                accept = False
        # 动画中「弃牌先离手、牌河后出现」的过渡帧会少一张；等牌河/副露事件出现再接受减牌。
        if accept and hand_total < prev_total and not (self_river_grew or self_meld_grew):
            accept = False
        if accept:
            st["hand"] = hand
            self._hand_candidate = None
        else:
            self._hand_candidate = hand if hand_total in (13, 14) else None
        self._hand = hand

        # 新一局：四家牌河同时清空而手牌在，重置
        new_total = sum(len(r["rivers"].get(s) or []) for s in SIDES)
        if new_total == 0 and sum(len(x) for x in st["rivers"]) > 6 and st["hand"]:
            st["rivers"] = [[], [], [], []]
            st["melds"] = [[], [], [], []]
            st["hand"] = []
            self._hand = None
            self._hand_candidate = None
            st["last_discard"] = None
            st["last_discard_seat"] = None
            self.last_discard_ts = None

        # 牌河/副露：只增不减；记录最近一张弃牌与座位（0=自己，1=右家…）
        for k, side in enumerate(SIDES):
            new = [base(t) for t in r["rivers"].get(side) or []]
            if len(new) > len(st["rivers"][k]):
                st["rivers"][k] = new
                if new:
                    st["last_discard"] = new[-1]
                    st["last_discard_seat"] = k
                    self.last_discard_ts = time.time()
            melds = r["melds"].get(side) or []
            if len(melds) > len(st["melds"][k]):
                st["melds"][k] = melds

        # phase=1 只在合计 14 张时置位；有副露后纯手牌可能只有 11/8/5 张。
        total_hand = len(st["hand"]) + 3 * len(st["melds"][0])
        st["phase"] = 1 if total_hand == 14 else 0

        if r.get("dora_indicators"):
            st["dora"] = [base(t) for t in r["dora_indicators"]]
        rnd = r.get("round") or {}
        bk = {"東": "E", "南": "S", "西": "W", "北": "N",
              "E": "E", "S": "S", "W": "W", "N": "N"}.get(str(rnd.get("bakaze") or ""), None)
        if bk:
            st["bakaze"] = bk
        for key in ("kyoku", "honba", "kyotaku", "wall_left"):
            if rnd.get(key) is not None:
                st[key] = rnd[key]
        if r.get("scores") and all(s is not None for s in r["scores"]):
            st["scores"] = [int(x) for x in r["scores"]]
        return st


# ------------------------------------------------------------------ 校验
def eval_session(session: Path, paipu: Path, me: int, offset: float, stride: int = 8,
                 hand_model=None, tile_model=None, limit: int = 0, quiet: bool = False):
    from tools.advisor.ocr.build_verified import load_game
    from tools.advisor.ocr.labels import canon

    g = load_game(str(paipu), me)
    snaps, ab = g["snaps"], g["ab"]
    tr = Tracker(hand_model, tile_model)
    stats = Counter()
    hand_ok = hand_n = 0
    riv_tiles = riv_ok = 0
    riv_cnt_ok = riv_cnt_n = 0
    meld_ok = meld_n = 0
    n = 0
    for j in sorted(session.joinpath("frames").glob("*.json"))[::stride]:
        d = json.loads(j.read_text())
        img = Path(str(j)[:-5] + ".jpg")
        if not img.exists():
            continue
        i = bisect.bisect_left(ab, d["ts"] + offset) - 1
        if i < 0:
            continue
        truth = snaps[i]["state"]
        arr = np.asarray(L.norm_image(Image.open(img).convert("RGB")))
        st = tr.update(arr)
        if not st or not st["hand"]:
            continue
        n += 1
        # 手牌（赤五按普通五比较）
        if Counter(map(base, st["hand"])) == Counter(map(base, truth["hand"])):
            hand_ok += 1
        hand_n += 1
        # 牌河
        for k in range(4):
            exp = [canon(r["tile"]) for r in truth["rivers"][k]]
            got = st["rivers"][k]
            riv_cnt_n += 1
            if len(exp) == len(got):
                riv_cnt_ok += 1
                for a, b in zip(got, exp):
                    riv_tiles += 1
                    riv_ok += base(a) == base(b)
        # 副露（按数量 + 首张）
        for k in range(4):
            tm = truth["melds"][k]
            pm = st["melds"][k]
            meld_n += 1
            def _tiles(m):
                out = []
                for t in m:
                    ts = t["tiles"] if isinstance(t, dict) else t
                    out.extend(base(x) if isinstance(x, str) else base(x.get("tile", "")) for x in ts)
                return Counter(out)
            if len(tm) == len(pm) and _tiles(tm) == _tiles(pm):
                meld_ok += 1
        if limit and n >= limit:
            break
    out = dict(frames=n,
               hand=round(hand_ok / max(1, hand_n), 3),
               river_tile=round(riv_ok / max(1, riv_tiles), 3),
               river_cnt=round(riv_cnt_ok / max(1, riv_cnt_n), 3),
               meld=round(meld_ok / max(1, meld_n), 3))
    if not quiet:
        print(f"frames={n} hand={out['hand']} river_tile={out['river_tile']} "
              f"river_cnt={out['river_cnt']} meld={out['meld']}")
    return out


# ------------------------------------------------------------------ 实时
def grab(window: str | None):
    from PIL import ImageGrab
    if window:
        from tools.advisor.capture import find_window_rect
        box = find_window_rect(window)
        if box is None:
            raise SystemExit(f"window not found: {window}")
        return np.asarray(ImageGrab.grab(bbox=box).convert("RGB"))
    return np.asarray(ImageGrab.grab().convert("RGB"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="")
    ap.add_argument("--paipu", default="")
    ap.add_argument("--me", type=int, default=0)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--window", default="")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tile-model", default=None)
    ap.add_argument("--suggest", action="store_true")
    ap.add_argument("--jsonl", default="")
    a = ap.parse_args(argv)

    if a.session:
        eval_session(Path(a.session), Path(a.paipu), a.me, a.offset, a.stride,
                     a.model, a.tile_model, a.limit)
        return 0

    tr = Tracker(a.model, a.tile_model)
    eng = sess = None
    if a.suggest:
        from tools.advisor import suggest
        eng, sess = suggest.load()
    print("live loop, Ctrl-C to stop", flush=True)
    try:
        while True:
            arr = L.norm_image(Image.fromarray(grab(a.window or None)))
            st = tr.update(np.asarray(arr))
            if st and st["hand"]:
                line = (f"{st['bakaze']}{st['kyoku']} {st['honba']}本场 {st['scores']} "
                        f"手牌{len(st['hand'])} 河{[len(x) for x in st['rivers']]}")
                if a.suggest and eng is not None:
                    try:
                        adv = suggest.suggest_state(eng, sess, st, top=3)
                        line += " 建议 " + ", ".join(f"{t}({p:.2f})" for t, p in adv["top"][:3])
                    except Exception as exc:      # 状态不合法时继续跑，不中断
                        line += f" 建议失败: {type(exc).__name__}: {exc}"
                print(line, flush=True)
                if a.jsonl:
                    with open(a.jsonl, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"ts": time.time(), "state": st}, ensure_ascii=False) + "\n")
            time.sleep(a.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
