"""牌谱任意时刻的状态重放（给识别监督/自校准用）。

paipu.Parser 只为「自己的决策」记录快照；这里在每次服务器记录动作后都抓一张
FrameState 快照，于是可以把任意截图时间映射到「该时刻桌面上应该是什么」。

输出 snapshots:
  [{t, abs_t, kyoku, kind, seat, action, state}, ...] 按 t 升序；
state 与 sidecar auto 同构（FrameState.to_dict），hand 为内部排序（非屏幕顺序）。

注意：Decision.state 是「动作前」状态；快照是「动作后」状态，
所以「动作前」= 上一条快照（start_kyoku 快照就是起手）。
"""
from __future__ import annotations

from pathlib import Path

from tools.advisor import paipu

_HANDLERS = (
    "RecordNewRound", "RecordDealTile", "RecordDiscardTile", "RecordChiPengGang",
    "RecordAnGangAddGang", "RecordHule", "RecordNoTile", "RecordLiuJu", "RecordBaBei",
    "RecordReach",
)


class SnapshotParser(paipu.Parser):
    """在父类每个事件处理完后抓一张完整状态。"""

    def __init__(self, doc: dict, me: int = 0, start_time: float | None = None):
        super().__init__(doc, me, start_time)
        self.snapshots: list[dict] = []
        # 相对座位的河槽空洞：被鸣走的牌在画面上留空槽，但 parser 的 rivers 仍保留。
        self.holes: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}

    def _snap(self, t: float, kind: str, seat: int = -1, action: str = "") -> None:
        st = self._frame().to_dict()
        st["river_holes"] = [list(self.holes[i]) for i in range(4)]
        self.snapshots.append({
            "t": round(float(t), 3),
            "abs_t": (self.start_time + float(t)) if self.start_time is not None else None,
            "kyoku": int(self.kyoku),
            "kind": kind,
            "seat": int(seat),
            "action": action,
            "state": st,
        })


def _make_handler(name: str):
    def handler(self, t, d):  # noqa: ANN001
        getattr(paipu.Parser, f"_on_{name}")(self, t, d)
        seat = int((d or {}).get("seat", -1) or -1)
        tile = str((d or {}).get("tile") or (d or {}).get("tiles") or "")
        self._snap(t, name, seat, tile)
    handler.__name__ = f"_on_{name}"
    return handler


for _n in _HANDLERS:
    if hasattr(paipu.Parser, f"_on_{_n}"):
        setattr(SnapshotParser, f"_on_{_n}", _make_handler(_n))


def _on_RecordNewRound(self, t, d):  # noqa: ANN001
    paipu.Parser._on_RecordNewRound(self, t, d)
    self.holes = {0: [], 1: [], 2: [], 3: []}
    self._snap(t, "RecordNewRound", -1, "")


SnapshotParser._on_RecordNewRound = _on_RecordNewRound


def _on_RecordChiPengGang(self, t, d):  # noqa: ANN001
    paipu.Parser._on_RecordChiPengGang(self, t, d)
    d = d or {}
    seat = int(d.get("seat", -1) or -1)
    tiles = d.get("tiles") or []
    froms = d.get("froms") or []
    if froms:
        victim_abs = int(froms[-1])
        if victim_abs != seat:
            rel = (victim_abs - self.me) % 4
            st = self._frame().to_dict()
            idx = len(st["rivers"][rel]) - 1
            if idx >= 0:
                self.holes[rel].append(idx)
    self._snap(t, "RecordChiPengGang", seat, str(tiles))


SnapshotParser._on_RecordChiPengGang = _on_RecordChiPengGang


def snapshots(path: str | Path, me: int = 3, start_time: float | None = None) -> list[dict]:
    doc = paipu._load_doc(path) if hasattr(paipu, "_load_doc") else None
    if doc is None:
        import json
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    p = SnapshotParser(doc, me, start_time)
    p.run()
    out = [s for s in p.snapshots if s["abs_t"] is not None]
    out.sort(key=lambda s: s["abs_t"])
    return out


def state_at(snaps: list[dict], abs_t: float) -> dict | None:
    """返回 abs_t 时刻桌面上的状态（最后一张不晚于 abs_t 的快照）。"""
    lo, hi = 0, len(snaps)
    while lo < hi:
        mid = (lo + hi) // 2
        if snaps[mid]["abs_t"] <= abs_t:
            lo = mid + 1
        else:
            hi = mid
    return snaps[lo - 1] if lo else None


def state_after(snaps: list[dict], abs_t: float) -> dict | None:
    """返回 abs_t 之后的第一张快照（用于「frame 在动作之后」的回退）。"""
    for s in snaps:
        if s["abs_t"] >= abs_t:
            return s
    return None
