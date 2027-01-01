"""对局牌谱（paipu JSON）解析：动作流 → 事件流 + 每个决策点的状态。

只做「结构解析 + 状态重建」，不做观测编码（交给 bridge.py）。输出：
- decisions：轮到自己做决定的每个时刻（打牌/立直/吃碰杠/和牌），
  附带该时刻的 FrameState dict（相对座位，0=自家），可直接写进 sidecar 的 auto；
- events：按时间排序的事件流，可导出为 mjai JSONL 复用现有工具；
- 每个决策点带绝对时间（head.start_time + passed），供 align.py 对齐截图。

支持的牌谱版本：2021-07-28 之后的 `actions` 格式（对局当前导出）。
旧版 `records` 格式会明确报错。

用法：
  python3 -m tools.advisor.paipu info paipu.json
  python3 -m tools.advisor.paipu decisions paipu.json --me 2 --out decisions.json
  python3 -m tools.advisor.paipu mjai paipu.json --me 2 --out game.mjai.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from tools.advisor.schema import FrameState, Meld, River

BAKAZE = "ESWN"
CPG = {0: "chi", 1: "pon", 2: "daiminkan"}


class PaipuError(ValueError):
    pass


# ---------------------------------------------------------------- 基础工具

def clean_tile(t) -> str:
    """对局牌面 → schema 牌面：'0m'→'5mr'，去掉明牌后缀 't'。"""
    t = str(t or "").strip()
    if not t:
        raise PaipuError("空牌面")
    if len(t) > 2 and t.endswith("t"):
        t = t[:-1]
    if t and t[0] == "0":
        return "5" + t[1] + "r"
    if len(t) == 2 and t[1] == "z" and t[0] in "1234567":
        # 对局字牌：1z..7z = 东/南/西/北/白/发/中
        return "ESWNPFC"[int(t[0]) - 1]
    return t


def kind_of(t: str) -> str:
    return t[:-1] if t.endswith("r") else t


def take(hand: list[str], tile: str) -> str:
    """从手牌里取出一张（优先精确匹配，其次同种牌，兼容赤五）。"""
    if tile in hand:
        return hand.pop(hand.index(tile))
    base = kind_of(tile)
    for i, h in enumerate(hand):
        if kind_of(h) == base:
            return hand.pop(i)
    raise PaipuError(f"手牌里没有 {tile}: {hand}")


# ---------------------------------------------------------------- 数据结构

@dataclass
class Event:
    t: float                 # 相对牌谱开始（秒）
    kind: str                # start_kyoku/tsumo/dahai/chi/pon/daiminkan/ankan/kakan/reach/hora/ryukyoku
    seat: int = -1           # 绝对座位；-1 表示全局事件
    tile: str = ""
    tiles: list[str] = field(default_factory=list)
    target: int = -1
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"t": round(self.t, 3), "kind": self.kind, "seat": self.seat}
        if self.tile:
            d["tile"] = self.tile
        if self.tiles:
            d["tiles"] = list(self.tiles)
        if self.target >= 0:
            d["target"] = self.target
        if self.extra:
            d["extra"] = dict(self.extra)
        return d


@dataclass
class Decision:
    t: float                 # 相对牌谱开始（秒）
    abs_t: float | None      # 绝对 unix 秒（head.start_time 缺失则 None）
    kyoku: int               # 0-based 局序号
    kind: str                # dahai/riichi/chi/pon/daiminkan/ankan/kakan/tsumo/ron
    seat: int                # 绝对座位（通常 == me）
    action: str              # 打出的牌 / 鸣的牌
    tiles: list[str]
    state: dict              # FrameState.to_dict()
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "t": round(self.t, 3),
            "abs_t": self.abs_t,
            "kyoku": self.kyoku,
            "kind": self.kind,
            "seat": self.seat,
            "action": self.action,
            "tiles": list(self.tiles),
            "state": self.state,
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------- 解析器

class Parser:
    def __init__(self, doc: dict, me: int = 0, start_time: float | None = None):
        if not isinstance(doc, dict):
            raise PaipuError("牌谱顶层不是对象")
        self.head = doc.get("head") or {}
        self.actions = _extract_actions(doc)
        self.me = int(me)
        if not 0 <= self.me <= 3:
            raise PaipuError("--me 必须是 0..3")
        self.warnings: list[str] = []

        start = start_time if start_time is not None else self.head.get("start_time")
        self.start_time = float(start) if start else None

        # 局状态（绝对座位）
        self.kyoku = -1
        self.chang = 0
        self.ju = 0
        self.ben = 0
        self.scores = [25000] * 4
        self.kyotaku = 0
        self.dora: list[str] = []
        self.kyoku_doras: list[list[str]] = []
        self.hands: list[list[str]] = [[], [], [], []]
        self.melds: list[list[dict]] = [[], [], [], []]
        self.rivers: list[list[River]] = [[], [], [], []]
        self.riichi = [False] * 4
        self.wall_left = 70
        self.ura: list[str] = []
        self.last_tsumo: str | None = None
        self.last_discard: str | None = None
        self.last_discard_seat: int | None = None

        self.events: list[Event] = []
        self.decisions: list[Decision] = []
        self.mjai: list[dict] = []
        self._kyoku_starts: list[dict] = []
        self._hora_win: dict | None = None

    # ------------------------------------------------------------ 状态快照

    def _frame(self) -> FrameState:
        me = self.me
        st = FrameState(
            bakaze=BAKAZE[self.chang % 4],
            kyoku=self.ju + 1,
            honba=self.ben,
            kyotaku=self.kyotaku,
            # seat 序号沿出牌顺序递增（self.ju=庄家 seat），自风位 = (me - ju) % 4；
            # 反过来写会把 S/N 对调（me=1/3 时庄家在自己左/右两家时会错）。
            jikaze=BAKAZE[(me - self.ju) % 4],
            scores=[self.scores[(me + i) % 4] for i in range(4)],
            hand=list(self.hands[me]),
            melds=[[Meld(m["type"], list(m["tiles"]), (m["from"] - me) % 4 if m["from"] >= 0 else -1)
                    for m in self.melds[(me + i) % 4]] for i in range(4)],
            rivers=[[River(r.tile, r.tsumogiri, r.riichi) for r in self.rivers[(me + i) % 4]]
                    for i in range(4)],
            dora=list(self.dora),
            ura=list(self.ura),
            wall_left=max(0, min(70, self.wall_left)),
            riichi=[self.riichi[(me + i) % 4] for i in range(4)],
        )
        return st

    def _decision(self, t: float, kind: str, seat: int, action: str,
                  tiles: list[str] | None = None, extra: dict | None = None) -> None:
        st = self._frame()
        sd = st.to_dict()
        if kind in ("chi", "pon", "daiminkan"):
            # 鸣牌窗口：obs 需要“被鸣的那张弃牌 + 打牌者”（相对座位，0=自家）
            target = (extra or {}).get("target")
            sd["last_discard"] = action
            sd["last_discard_seat"] = (
                (int(target) - self.me) % 4 if target is not None and int(target) >= 0 else None)
        d = Decision(
            t=t, abs_t=(self.start_time + t) if self.start_time is not None else None,
            kyoku=self.kyoku, kind=kind, seat=seat, action=action,
            tiles=list(tiles or ([action] if action else [])),
            state=sd, extra=dict(extra or {}),
        )
        # 决策合法性只做 warn，不中断（牌谱本身是事实，解析偏差要暴露出来）
        try:
            st.validate()
        except ValueError as e:
            d.extra["validate_error"] = str(e)
            self.warnings.append(f"kyoku{self.kyoku} t={t:.1f} {kind}: {e}")
        self.decisions.append(d)

    # ------------------------------------------------------------ 事件处理

    def run(self) -> "Parser":
        for a in self.actions:
            t = float(a.get("passed") or 0) / 1000.0
            typ = int(a.get("type") or 0)
            if typ != 1:
                continue  # user_input / user_event / game_event 不参与状态重建
            res = a.get("result") or {}
            name = str(res.get("name") or "").rsplit(".", 1)[-1]
            data = res.get("data") or {}
            fn = getattr(self, f"_on_{name}", None)
            if fn is None:
                self.warnings.append(f"忽略未支持记录 {name} @ {t:.1f}s")
                continue
            fn(t, data)
        return self

    def _on_RecordNewRound(self, t: float, d: dict) -> None:
        self.kyoku += 1
        self.chang = int(d.get("chang") or 0)
        self.ju = int(d.get("ju") or 0)
        self.ben = int(d.get("ben") or 0)
        self.scores = [int(x) for x in (d.get("scores") or [25000] * 4)]
        self.kyotaku = int(d.get("liqibang") or 0)
        self.hands = []
        for s in range(4):
            hand = [clean_tile(x) for x in (d.get(f"tiles{s}") or [])]
            expect = 14 if int(d.get("ju") or 0) == s else 13
            if len(hand) != expect:
                self.warnings.append(f"kyoku{self.kyoku} 座{s} 起手 {len(hand)} 张（应为 {expect}）")
            self.hands.append(hand)
        self.melds = [[], [], [], []]
        self.rivers = [[], [], [], []]
        self.riichi = [False] * 4
        self.dora = [clean_tile(x) for x in (d.get("doras") or []) if x]
        if not self.dora and d.get("dora"):
            self.dora = [clean_tile(d["dora"])]
        self.kyoku_doras.append(list(self.dora))
        self.wall_left = int(d.get("left_tile_count") or 70)
        self.ura = []
        self.last_tsumo = None
        self.last_discard = None
        self.last_discard_seat = None

        ev = Event(t, "start_kyoku", -1, extra={
            "chang": self.chang, "ju": self.ju, "ben": self.ben,
            "kyotaku": self.kyotaku, "scores": list(self.scores),
            "hands": [list(h) for h in self.hands], "dora": list(self.dora),
        })
        self.events.append(ev)
        self._kyoku_starts.append({"kyoku": self.kyoku, "t": t, "chang": self.chang,
                                   "ju": self.ju, "ben": self.ben})
        tehais = [list(h) for h in self.hands]
        oya = self.ju
        # mjai / libriichi 约定 start_kyoku 的每家都是 13 张，庄家的第 14 张
        # 由随后的一条 tsumo 事件给出；雀魂牌谱的 tiles0 直接给庄家 14 张。
        dealer_tsumo = None
        if 0 <= oya < 4 and len(tehais[oya]) == 14:
            dealer_tsumo = tehais[oya].pop()
        self.mjai.append({
            "type": "start_kyoku", "bakaze": BAKAZE[self.chang % 4],
            "dora_marker": self.dora[0] if self.dora else "1z",
            "kyoku": self.ju + 1, "honba": self.ben, "kyotaku": self.kyotaku,
            "scores": list(self.scores), "tehais": tehais,
            "oya": oya,
        })
        if dealer_tsumo is not None:
            self.mjai.append({"type": "tsumo", "actor": oya, "pai": dealer_tsumo})

    def _update_dora(self, doras) -> list[str]:
        """对局的 doras 有时是完整列表、有时只给新翻的牌，按长度合并。

        返回本次新增的宝牌指示牌（供 mjai 流补发 dora 事件）。
        """
        if not doras:
            return []
        tiles = [clean_tile(x) for x in doras if x]
        if not tiles:
            return []
        added: list[str] = []
        if len(tiles) > len(self.dora):
            added = tiles[len(self.dora):]
            self.dora = tiles
        elif len(tiles) == 1 and tiles[0] != (self.dora[-1] if self.dora else None):
            added = tiles
            self.dora = list(self.dora) + tiles
        if self.kyoku_doras:
            self.kyoku_doras[-1] = list(self.dora)
        return added

    def _on_RecordDealTile(self, t: float, d: dict) -> None:
        seat = int(d.get("seat") or 0)
        tile = clean_tile(d.get("tile"))
        added = self._update_dora(d.get("doras"))
        for marker in added:
            self.mjai.append({"type": "dora", "dora_marker": marker})
        self.hands[seat].append(tile)
        self.last_tsumo = tile
        if d.get("left_tile_count") is not None:
            self.wall_left = int(d["left_tile_count"])
        self.events.append(Event(t, "tsumo", seat, tile))
        self.mjai.append({"type": "tsumo", "actor": seat, "pai": tile})

    def _on_RecordDiscardTile(self, t: float, d: dict) -> None:
        seat = int(d.get("seat") or 0)
        tile = clean_tile(d.get("tile"))
        liqi = bool(d.get("is_liqi"))
        moqie = bool(d.get("moqie"))
        if seat == self.me:
            self._decision(t, "riichi" if liqi else "dahai", seat, tile,
                           extra={"moqie": moqie})
        try:
            take(self.hands[seat], tile)
        except PaipuError as e:
            self.warnings.append(f"t={t:.1f} 座{seat} 打牌: {e}")
        added = self._update_dora(d.get("doras"))
        for marker in added:
            self.mjai.append({"type": "dora", "dora_marker": marker})
        self.rivers[seat].append(River(tile, moqie, liqi))
        if liqi and not self.riichi[seat]:
            self.riichi[seat] = True
            self.scores[seat] -= 1000
            self.kyotaku += 1000
        self.last_discard = tile
        self.last_discard_seat = seat
        if liqi:
            self.events.append(Event(t, "reach", seat, tile))
            self.mjai.append({"type": "reach", "actor": seat})
        self.events.append(Event(t, "dahai", seat, tile, extra={"tsumogiri": moqie}))
        self.mjai.append({"type": "dahai", "actor": seat, "pai": tile, "tsumogiri": moqie})
        if liqi:
            self.mjai.append({"type": "reach_accepted", "actor": seat})

    def _on_RecordChiPengGang(self, t: float, d: dict) -> None:
        seat = int(d.get("seat") or 0)
        typ = int(d.get("type") or 0)
        kind = CPG.get(typ)
        if kind is None:
            self.warnings.append(f"未知鸣牌类型 {typ} @ {t:.1f}s")
            return
        added = self._update_dora(d.get("doras"))
        for marker in added:
            self.mjai.append({"type": "dora", "dora_marker": marker})
        tiles = [clean_tile(x) for x in (d.get("tiles") or [])]
        froms = [int(x) for x in (d.get("froms") or [])]
        target = next((f for f in froms if f != seat), -1)
        called_i = next((i for i, f in enumerate(froms) if f != seat), len(tiles) - 1)
        called = tiles[called_i] if tiles else ""
        consumed = tiles[:called_i] + tiles[called_i + 1:]

        if seat == self.me:
            self._decision(t, kind, seat, called, tiles=tiles, extra={"target": target})

        for c in consumed:
            try:
                take(self.hands[seat], c)
            except PaipuError as e:
                self.warnings.append(f"t={t:.1f} 座{seat} {kind}: {e}")
        # 被鸣走的牌从牌河里消失（界面只显示河里的牌，模型/实时状态也按可见牌河计）。
        # 优先精确匹配赤五，其次按同种牌回退。
        if target >= 0 and called:
            river = self.rivers[target]
            hit = next((i for i in range(len(river) - 1, -1, -1)
                        if river[i].tile == called), None)
            if hit is None:
                base = kind_of(called)
                hit = next((i for i in range(len(river) - 1, -1, -1)
                            if kind_of(river[i].tile) == base), None)
            if hit is None:
                self.warnings.append(f"t={t:.1f} 座{seat} {kind}: 牌河里找不到 {called}")
            else:
                river.pop(hit)
        self.melds[seat].append({"type": kind, "tiles": tiles, "from": target})
        self.events.append(Event(t, kind, seat, called, tiles=list(tiles), target=target))
        self.mjai.append({"type": kind, "actor": seat, "target": target,
                          "pai": called, "consumed": consumed})

    def _on_RecordAnGangAddGang(self, t: float, d: dict) -> None:
        seat = int(d.get("seat") or 0)
        tile = clean_tile(d.get("tiles"))
        typ = int(d.get("type") or 0)
        is_kakan = any(m["type"] == "pon" and kind_of(m["tiles"][0]) == kind_of(tile)
                       for m in self.melds[seat])
        if typ == 2:
            is_kakan = True
        elif typ == 3:
            is_kakan = False
        kind = "kakan" if is_kakan else "ankan"
        if seat == self.me:
            self._decision(t, kind, seat, tile)
        try:
            if is_kakan:
                take(self.hands[seat], tile)
                for m in self.melds[seat]:
                    if m["type"] == "pon" and kind_of(m["tiles"][0]) == kind_of(tile):
                        m["type"] = "kakan"
                        m["tiles"].append(tile)
                        break
            else:
                for _ in range(4):
                    take(self.hands[seat], tile)
                self.melds[seat].append({"type": "ankan", "tiles": [tile] * 4, "from": -1})
        except PaipuError as e:
            self.warnings.append(f"t={t:.1f} 座{seat} {kind}: {e}")
        added = self._update_dora(d.get("doras"))
        self.events.append(Event(t, kind, seat, tile))
        if is_kakan:
            self.mjai.append({"type": "kakan", "actor": seat, "pai": tile,
                              "consumed": [tile] * 3})
        else:
            self.mjai.append({"type": "ankan", "actor": seat, "consumed": [tile] * 4})
        for marker in added:
            self.mjai.append({"type": "dora", "dora_marker": marker})

    def _on_RecordHule(self, t: float, d: dict) -> None:
        hules = d.get("hules") or []
        h = next((x for x in hules if int(x.get("seat", -1)) == self.me),
                 hules[0] if hules else {})
        seat = int(h.get("seat", -1))
        zimo = bool(h.get("zimo"))
        # 对局 ron 的 hule 可能没 seat 字段，用 lines 的首个二元组 (who, from)。
        target = -1 if zimo else (self.last_discard_seat or -1)
        lines = h.get("lines") or []
        if lines and isinstance(lines[0], str) and len(lines[0]) >= 2:
            pair = lines[0]
            # lines 的二元组是 (放铳者, 和了者)
            if seat < 0:
                seat = int(pair[1])
            if not zimo and len(pair) >= 2:
                target = int(pair[0])
        hu_tile = clean_tile(h.get("hu_tile")) if h.get("hu_tile") else ""
        if seat == self.me:
            self._decision(t, "tsumo" if zimo else "ron", seat, hu_tile,
                           extra={"target": target})
        if d.get("scores") and len(d["scores"]) == 4:
            self.scores = [int(x) for x in d["scores"]]
        ura: list[str] = []
        for hh in hules:
            ura.extend(clean_tile(x) for x in (hh.get("li_doras") or []) if x)
        self.ura = ura
        self.kyotaku = 0
        self.events.append(Event(t, "hora", seat, hu_tile, target=target,
                                 extra={"deltas": d.get("delta_scores"), "ura": ura}))
        self.mjai.append({"type": "hora", "actor": seat,
                          "target": seat if zimo else target,
                          "pai": hu_tile})
        self.mjai.append({"type": "end_kyoku"})

    def _on_RecordNoTile(self, t: float, d: dict) -> None:
        players = d.get("players") or []
        deltas = [0, 0, 0, 0]
        if players and all(isinstance(p, dict) for p in players):
            try:
                self.scores = [int(p.get("old_scores", 0)) + int(p.get("delta_scores", 0))
                               for p in players]
                deltas = [int(p.get("delta_scores", 0)) for p in players]
            except (TypeError, ValueError):
                pass
        self.events.append(Event(t, "ryukyoku", -1,
                                 extra={"liujumanguan": bool(d.get("liujumanguan")),
                                        "deltas": deltas}))
        self.mjai.append({"type": "ryukyoku", "reason": "exhaustive_draw"})
        self.mjai.append({"type": "end_kyoku"})

    def _on_RecordLiuJu(self, t: float, d: dict) -> None:
        self.events.append(Event(t, "ryukyoku", -1, extra={"type": int(d.get("type") or 0)}))
        self.mjai.append({"type": "ryukyoku", "reason": "abortive_draw"})
        self.mjai.append({"type": "end_kyoku"})

    def _on_RecordBaBei(self, t: float, d: dict) -> None:
        self.warnings.append(f"t={t:.1f} 拔北（三麻）：当前 4 麻 schema 不支持，已跳过")
        seat = int(d.get("seat") or 0)
        tile = clean_tile(d.get("tile")) if d.get("tile") else "N"
        try:
            take(self.hands[seat], tile)
        except PaipuError:
            pass

    # ------------------------------------------------------------ 输出

    def result(self) -> dict:
        return {
            "paipu": None,
            "me": self.me,
            "head": {
                "uuid": self.head.get("uuid"),
                "start_time": self.start_time,
                "end_time": self.head.get("end_time"),
                "mode": (((self.head.get("config") or {}).get("mode") or {}).get("mode")),
                "detail_rule": (((self.head.get("config") or {}).get("mode") or {}).get("detail_rule")),
            },
            "kyoku_starts": self._kyoku_starts,
            "decisions": [x.to_dict() for x in self.decisions],
            "events": [e.to_dict() for e in self.events],
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------- 入口

def _extract_actions(doc: dict) -> list[dict]:
    data = doc.get("data", doc)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("actions"), list):
            return data["actions"]
        inner = data.get("data")
        if isinstance(inner, dict):
            if isinstance(inner.get("actions"), list):
                return inner["actions"]
            if isinstance(inner.get("records"), list):
                raise PaipuError("这是 2021-07 之前的旧 records 格式，暂不支持；"
                                 "请在对局客户端重新导出/另存牌谱")
    raise PaipuError("找不到 data.actions（不是对局牌谱 JSON？）")


def load_doc(doc: dict, me: int = 0, start_time: float | None = None) -> Parser:
    return Parser(doc, me, start_time).run()


def load(path: str, me: int = 0, start_time: float | None = None) -> Parser:
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return Parser(doc, me, start_time).run()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="对局 paipu → 决策点/事件/mjai")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="打印基本信息与警告")
    p_info.add_argument("path")

    p_dec = sub.add_parser("decisions", help="导出决策点 + 状态")
    p_dec.add_argument("path")
    p_dec.add_argument("--me", type=int, default=0)
    p_dec.add_argument("--out")

    p_mjai = sub.add_parser("mjai", help="导出 mjai JSONL")
    p_mjai.add_argument("path")
    p_mjai.add_argument("--me", type=int, default=0)
    p_mjai.add_argument("--out")

    args = ap.parse_args(argv)
    try:
        p = load(args.path, getattr(args, "me", 0))
    except (PaipuError, OSError, json.JSONDecodeError) as e:
        print(f"[paipu] {e}", file=sys.stderr)
        return 2

    if args.cmd == "info":
        r = p.result()
        print(f"uuid     = {r['head']['uuid']}")
        print(f"start    = {r['head']['start_time']}")
        print(f"mode     = {r['head']['mode']} / {r['head']['detail_rule']}")
        print(f"kyoku    = {len(r['kyoku_starts'])}")
        print(f"events   = {len(r['events'])}")
        print(f"decisions= {len(r['decisions'])}  (me={p.me})")
        for w in p.warnings[:20]:
            print(f"  ! {w}")
        if p.decisions:
            d0 = p.decisions[0]
            print(f"first    = t={d0.t:.1f} {d0.kind} {d0.action} hand={len(d0.state['hand'])}"
                  f" melds={[len(x) for x in d0.state['melds']]}")
        return 0

    if args.cmd == "decisions":
        r = p.result()
        text = json.dumps(r, ensure_ascii=False, indent=1)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"[paipu] {len(r['decisions'])} decisions → {args.out}")
        else:
            print(text)
        for w in p.warnings[:20]:
            print(f"[paipu] warn: {w}", file=sys.stderr)
        return 0

    if args.cmd == "mjai":
        lines = "\n".join(json.dumps(x, ensure_ascii=False) for x in p.mjai)
        if args.out:
            Path(args.out).write_text(lines + "\n", encoding="utf-8")
            print(f"[paipu] {len(p.mjai)} mjai events → {args.out}")
        else:
            print(lines)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
