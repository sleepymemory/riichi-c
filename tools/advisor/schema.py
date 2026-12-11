"""牌桌状态数据模型（advisor 采集/标注工具的公共 schema）。

设计目标：
- 能无损表达模型 obs 需要的"公开信息 + 自家手牌"；
- 人可读、可手改（JSON 里是牌面字符串，不是 34 维数组）；
- 后续 CV 识别器只需产出同样的 dict，review 工具只负责纠错。

牌面编码：
  数牌  "1m".."9m", "1p".."9p", "1s".."9s"
  赤五  "5mr", "5pr", "5sr"
  字牌  "E","S","W","N"（东南西北） "P"（白） "F"（发） "C"（中）
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict

SUITS = ("m", "p", "s")
HONORS = ("E", "S", "W", "N", "P", "F", "C")

# 34 种牌（不含赤），顺序与 libriichi 一致：m1-9, p1-9, s1-9, E,S,W,N,P,F,C
KINDS = [f"{i}{s}" for s in SUITS for i in range(1, 10)] + list(HONORS)
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}

AKA = {"5mr", "5pr", "5sr"}
AKA_BASE = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}


def norm_tile(t: str) -> str:
    """把各种写法收敛到标准写法（大小写、'1M'、'm1' 之类）。"""
    t = t.strip()
    if not t:
        raise ValueError("空牌面")
    low = t.lower()
    if low in ("e", "s", "w", "n", "p", "f", "c"):
        return low.upper()
    if len(low) == 2 and low[0].isdigit() and low[1] in SUITS:
        return low
    if low in ("5mr", "5pr", "5sr"):
        return low
    if len(low) == 2 and low[1].isdigit() and low[0] in SUITS:
        return low[1] + low[0]
    raise ValueError(f"无法识别的牌面: {t!r}")


def base_of(t: str) -> str:
    return AKA_BASE.get(t, t)


def kind_of(t: str) -> int:
    return KIND_INDEX[base_of(t)]


def is_aka(t: str) -> bool:
    return t in AKA


_TOKEN = re.compile(r"5[mps]r|[1-9][mps]|[ESWNPFC]", re.IGNORECASE)
_SEP = re.compile(r"[\s,，;；]+")


def parse_tiles(text: str) -> list[str]:
    """解析牌串，允许空格/逗号分隔，也允许紧凑写法 '1m2m3m'。"""
    if not text:
        return []
    clean = _SEP.sub("", text)
    toks = [m.group(0) for m in _TOKEN.finditer(clean)]
    if "".join(toks).lower() != clean.lower():
        bad = clean
        for t in toks:
            bad = bad.replace(t, "", 1)
        raise ValueError(f"无法识别的牌面片段: {bad!r}（输入: {text!r}）")
    return [norm_tile(t) for t in toks]


def counts34(tiles: list[str]) -> list[int]:
    c = [0] * 34
    for t in tiles:
        c[kind_of(t)] += 1
    return c


def validate_tiles(tiles: list[str], where: str = "hand") -> None:
    """同一张牌（含赤五与其普通五）最多 4 张。"""
    c = counts34(tiles)
    for i, n in enumerate(c):
        if n > 4:
            raise ValueError(f"{where}: {KINDS[i]} 出现 {n} 张")


@dataclass
class Meld:
    type: str = ""            # chi | pon | daiminkan | ankan | kakan
    tiles: list[str] = field(default_factory=list)
    from_seat: int = -1       # 相对座位（0=自家）；副露来源，暗杠 -1

    def to_dict(self) -> dict:
        return {"type": self.type, "tiles": list(self.tiles), "from": self.from_seat}


@dataclass
class River:
    tile: str = ""
    tsumogiri: bool = False   # 是否为摸切
    riichi: bool = False      # 这张是否为立直宣言牌


@dataclass
class FrameState:
    """一帧的完整状态。scores/手牌/牌河全部用相对座位：0=自家，1=下家，2=对家，3=上家。"""
    bakaze: str = "E"
    kyoku: int = 1            # 1-4
    honba: int = 0
    kyotaku: int = 0
    jikaze: str = "E"         # 自家自风
    scores: list[int] = field(default_factory=lambda: [25000] * 4)
    hand: list[str] = field(default_factory=list)
    melds: list[list[Meld]] = field(default_factory=lambda: [[], [], [], []])
    rivers: list[list[River]] = field(default_factory=lambda: [[], [], [], []])
    dora: list[str] = field(default_factory=list)
    ura: list[str] = field(default_factory=list)
    wall_left: int = 70
    riichi: list[bool] = field(default_factory=lambda: [False] * 4)

    # ---- 序列化 ----
    def to_dict(self) -> dict:
        return {
            "bakaze": self.bakaze,
            "kyoku": self.kyoku,
            "honba": self.honba,
            "kyotaku": self.kyotaku,
            "jikaze": self.jikaze,
            "scores": list(self.scores),
            "hand": list(self.hand),
            "melds": [[m.to_dict() for m in seat] for seat in self.melds],
            "rivers": [[{"tile": r.tile, "tsumo": r.tsumogiri, "riichi": r.riichi} for r in seat]
                       for seat in self.rivers],
            "dora": list(self.dora),
            "ura": list(self.ura),
            "wall_left": self.wall_left,
            "riichi": list(self.riichi),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FrameState":
        st = cls()
        st.bakaze = d.get("bakaze", "E")
        st.kyoku = int(d.get("kyoku", 1))
        st.honba = int(d.get("honba", 0))
        st.kyotaku = int(d.get("kyotaku", 0))
        st.jikaze = d.get("jikaze", "E")
        st.scores = [int(x) for x in d.get("scores", [25000] * 4)]
        st.hand = [norm_tile(t) for t in d.get("hand", [])]
        st.melds = [[Meld(m.get("type", ""), [norm_tile(t) for t in m.get("tiles", [])], int(m.get("from", -1)))
                     for m in seat] for seat in d.get("melds", [[], [], [], []])]
        st.rivers = [[River(norm_tile(r["tile"]), bool(r.get("tsumo")), bool(r.get("riichi")))
                      for r in seat] for seat in d.get("rivers", [[], [], [], []])]
        st.dora = [norm_tile(t) for t in d.get("dora", [])]
        st.ura = [norm_tile(t) for t in d.get("ura", [])]
        st.wall_left = int(d.get("wall_left", 70))
        st.riichi = [bool(x) for x in d.get("riichi", [False] * 4)]
        return st

    def validate(self) -> None:
        validate_tiles(self.hand, "hand")
        n_melds = len(self.melds[0])
        want = 14 - 3 * n_melds
        if len(self.hand) not in (want, want - 1):
            raise ValueError(f"手牌 {len(self.hand)} 张，与副露 {n_melds} 组不匹配（应为 {want} 或 {want - 1}）")
        for seat in range(4):
            validate_tiles([r.tile for r in self.rivers[seat]], f"river{seat}")
            for m in self.melds[seat]:
                validate_tiles(m.tiles, f"meld{seat}")
        if not (0 <= self.wall_left <= 70):
            raise ValueError("wall_left 应在 0..70")


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
