"""对局 paipu → tenhou.net/6 日志（给 mjai-reviewer 用）。

mjai-reviewer 只吃 tenhou6 JSON；这里把对局 actions 流（经 paipu.Parser 重建）
翻译成 tenhou6 的每局结构：meta/scores/dora/ura + 四家 haipai/takes/discards + results。

用法：
  python3 -m tools.advisor.p2tenhou data/paipu/game1.json --me 3 -o /tmp/game1.tenhou.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.advisor import paipu

SUIT = {"m": 1, "p": 2, "s": 3}
HONOR = {"E": 1, "S": 2, "W": 3, "N": 4, "P": 5, "F": 6, "C": 7}  # 东南西北白发中


def tcode(t: str) -> str:
    """schema 牌面 → tenhou 两位码：'5mr'→'51'，'E'→'41'。"""
    t = str(t)
    red = t.endswith("r")
    if red:
        t = t[:-1]
    if t in HONOR:
        return str(40 + HONOR[t])
    num, suit = int(t[0]), t[1]
    if red:
        if suit == "m":
            return "51"
        if suit == "p":
            return "52"
        return "53"
    return str(SUIT[suit] * 10 + num)


def pos_of_kan(actor: int, target: int) -> int:
    """大明杠的 'm' 位置：上家 0 / 对家 2 / 下家 6。"""
    return {0: 0, 2: 2, 4: 6}[pos_of(actor, target)]


def pos_of(actor: int, target: int) -> int:
    """上家/对家/下家 → naki 里标记字符的位置（0/2/4）。"""
    if target == (actor + 3) % 4:
        return 0
    if target == (actor + 2) % 4:
        return 2
    if target == (actor + 1) % 4:
        return 4
    raise paipu.PaipuError(f"非法鸣牌来源 actor={actor} target={target}")


class Konv:
    def __init__(self, me: int, start_time: float | None, disp: str):
        self.me = me
        self.start_time = start_time
        self.disp = disp
        self.kyokus: list[dict] = []
        self.cur: dict | None = None
        self.pon_from: dict[tuple[int, str], int] = {}
        self.expect_dahai = [False] * 4
        self.skip_dahai = [False] * 4
        self.warnings: list[str] = []

    # ---- 每局 ----
    def begin(self, ev) -> None:
        ex = ev.extra
        self.cur = {
            "meta": [int(ex["chang"]) * 4 + int(ex["ju"]), int(ex["ben"]), int(ex["kyotaku"])],
            "scores": [int(x) for x in ex["scores"]],
            "dora": [int(tcode(ex["dora"][0]))] if ex.get("dora") else [],
            "ura": [],
            "haipai": [],
            "takes": [[] for _ in range(4)],
            "discards": [[] for _ in range(4)],
            "results": None,
        }
        # 庄家的 tilesX 是 14 张（含第一摸），tenhou6 要求 13 张配牌 + 第一摸进 takes。
        ju = int(ex["ju"])
        for s in range(4):
            hs = [tcode(t) for t in ex["hands"][s]]
            if len(hs) == 14:
                extra = int(hs[13])
                hs = hs[:13]
                if s == ju and (not self.cur["takes"][s] or self.cur["takes"][s][0] != extra):
                    self.cur["takes"][s].append(extra)
            self.cur["haipai"].append([int(x) for x in hs])
        self.pon_from = {}
        self.expect_dahai = [False] * 4
        self.skip_dahai = [False] * 4

    def finish(self, results) -> None:
        if self.cur is None:
            return
        self.cur["results"] = results
        self.kyokus.append(self.cur)
        self.cur = None

    def out(self) -> dict:
        logs = []
        for k in self.kyokus:
            row = [k["meta"], k["scores"], k["dora"], k["ura"]]
            for s in range(4):
                row.append(k["haipai"][s])
                row.append(k["takes"][s])
                row.append(k["discards"][s])
            row.append(k["results"])
            logs.append(row)
        return {"log": logs, "name": self.names, "rule": {
            "disp": self.disp, "aka": 1, "aka51": 0, "aka52": 0, "aka53": 0}}

    def add(self, ev) -> None:
        k = ev.kind
        if k == "start_kyoku":
            self.begin(ev)
            return
        cur = self.cur
        if cur is None:
            return
        if k == "tsumo":
            cur["takes"][ev.seat].append(int(tcode(ev.tile)))
        elif k == "reach":
            cur["discards"][ev.seat].append("r" + tcode(ev.tile))
            self.skip_dahai[ev.seat] = True
        elif k == "dahai":
            if self.skip_dahai[ev.seat]:
                self.skip_dahai[ev.seat] = False
                return
            # 统一用实际牌编码：tenhou 的 60(摸切) 需要按 take 顺序回填，
            # 首巡没有 take 时会变成 ?，导致 mjai 转换失败。
            cur["discards"][ev.seat].append(int(tcode(ev.tile)))
        elif k == "chi":
            called = tcode(ev.tile)
            others = [tcode(t) for t in ev.tiles]
            others.remove(called)
            cur["takes"][ev.seat].append("c" + called + "".join(others))
        elif k == "pon" and len(ev.tiles) == 4:
            # 部分对局牌谱把大明杠编码成 type=1 的 4 张牌
            pos = pos_of_kan(ev.seat, ev.target)
            tiles = [tcode(t) for t in ev.tiles]
            called = tcode(ev.tile)
            if called in tiles:
                tiles.remove(called)
                tiles.insert(pos // 2, called)
            s = ""
            for i, t in enumerate(tiles):
                s += ("m" + t) if i == pos // 2 else t
            cur["takes"][ev.seat].append(s)
        elif k == "pon":
            pos = pos_of(ev.seat, ev.target)  # 0/2/4
            k = pos // 2                     # 牌在下标 k（target 由 p 的位置决定）
            tiles = [tcode(t) for t in ev.tiles]
            called = tcode(ev.tile)
            if called in tiles:
                tiles.remove(called)
                tiles.insert(k, called)
            s = "".join(("p" + t) if i == k else t for i, t in enumerate(tiles))
            cur["takes"][ev.seat].append(s)
            self.pon_from[(ev.seat, tiles[k])] = ev.target
        elif k == "daiminkan":
            pos = pos_of_kan(ev.seat, ev.target)
            tiles = [tcode(t) for t in ev.tiles]
            called = tcode(ev.tile)
            if called in tiles:
                tiles.remove(called)
                tiles.insert(pos // 2, called)
            s = ""
            for i, t in enumerate(tiles):
                s += ("m" + t) if i == pos // 2 else t
            cur["takes"][ev.seat].append(s)
        elif k == "ankan":
            t = tcode(ev.tile)
            cur["discards"][ev.seat].append(t * 3 + "a" + t)
        elif k == "kakan":
            t = tcode(ev.tile)
            src = self.pon_from.get((ev.seat, t), (ev.seat + 3) % 4)
            pos = pos_of(ev.seat, src)
            s = ""
            for i in range(4):
                s += ("k" + t) if i == pos // 2 else t
            cur["discards"][ev.seat].append(s)
        elif k == "hora":
            deltas = ev.extra.get("deltas")
            if deltas is None:
                self.warnings.append("和了记录缺 delta_scores，置零")
                deltas = [0, 0, 0, 0]
            target = ev.seat if ev.target < 0 else ev.target
            cur["ura"] = [int(tcode(t)) for t in ev.extra.get("ura") or []]
            self.finish(["和了", [int(x) for x in deltas], [ev.seat, target]])
        elif k == "ryukyoku":
            deltas = ev.extra.get("deltas") or [0, 0, 0, 0]
            ms = [0, 0, 0]
            for d in (deltas,):
                if abs(int(d[0])) == 3000 and abs(int(d[1])) == 1000 and abs(int(d[2])) == 1000:
                    ms = [int(d[0]), int(d[1]), int(d[2])]
            self.finish(["流局", [int(x) for x in deltas]])
        else:
            self.warnings.append(f"忽略事件 {k}")


def convert(path: str, me: int = 0, disp: str = "鳳南喰赤") -> Konv:
    p = paipu.load(path, me)
    k = Konv(me, p.start_time, disp)
    accs = list((p.head.get("accounts") or [{}] * 4)[:4])
    order = [None] * 4
    used = set()
    for a in accs:
        s_ = a.get("seat")
        if isinstance(s_, int) and 0 <= s_ < 4 and s_ not in used:
            order[s_] = a; used.add(s_)
    rest = [a for a in accs if a not in order]
    for i in range(4):
        if order[i] is None and rest:
            order[i] = rest.pop(0)
    names = [str((a or {}).get("nickname") or (a or {}).get("account_name") or f"P{i}")
             for i, a in enumerate(order)]
    k.names = names
    for ev in p.events:
        k.add(ev)
    if k.cur is not None:
        k.finish(["流局", [0, 0, 0, 0]])
    for kk, dd in zip(k.kyokus, p.kyoku_doras):
        kk["dora"] = [int(tcode(t)) for t in dd]
    k.warnings.extend(p.warnings)
    return k


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--me", type=int, default=0)
    ap.add_argument("--disp", default="鳳南喰赤")
    ap.add_argument("-o", "--out", default="/tmp/game.tenhou.json")
    args = ap.parse_args(argv)
    try:
        k = convert(args.path, args.me, args.disp)
    except (paipu.PaipuError, OSError, json.JSONDecodeError) as e:
        print(f"[p2tenhou] {e}", file=sys.stderr)
        return 2
    text = json.dumps(k.out(), ensure_ascii=False)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"[p2tenhou] kyoku={len(k.kyokus)} → {args.out} ({len(text)}B)")
    for w in k.warnings[:20]:
        print(f"  ! {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
