"""牌谱 → 网页复盘用的逐步快照。

输出 JSON：
  {meta: {uuid, me, players:[{name, seat, level}...], start_time},
   steps: [{t, rec, data, st:{chang,ju,ben,scores,kyotaku,dora,wall,
                              hands[4], melds[4], rivers[4], riichi[4],
                              last_discard, last_seat}}]}

座位都是**绝对座位**；网页按 me 旋转成 下/右/上/左。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.advisor import paipu


class Replay(paipu.Parser):
    def __init__(self, doc: dict, me: int = 0):
        super().__init__(doc, me, None)
        self.steps: list[dict] = []
        self.agari = None

    def _snap(self) -> dict:
        return {
            "chang": self.chang, "ju": self.ju, "ben": self.ben,
            "scores": list(self.scores), "kyotaku": self.kyotaku,
            "dora": list(self.dora), "wall": self.wall_left,
            "hands": [list(h) for h in self.hands],
            "melds": [[dict(m) for m in ms] for ms in self.melds],
            "rivers": [[{"t": r.tile, "z": bool(r.tsumogiri), "r": bool(r.riichi)}
                        for r in rv] for rv in self.rivers],
            "riichi": list(self.riichi),
            "last": self.last_discard, "last_seat": self.last_discard_seat,
            "agari": self.agari,
        }

    def _on_RecordHule(self, t: float, d: dict) -> None:
        super()._on_RecordHule(t, d)
        hs = d.get("hules") or []
        if hs:
            h = hs[0]
            fans = h.get("fans") or []
            han = sum(int(f.get("val") or 1) for f in fans)
            han += len(h.get("doras") or []) + len(h.get("li_doras") or [])
            self.agari = {
                "seat": int(h.get("seat", -1)),
                "hu_tile": paipu.clean_tile(h.get("hu_tile")) if h.get("hu_tile") else "",
                "zimo": bool(h.get("zimo")),
                "hand": [paipu.clean_tile(x) for x in (h.get("hand") or [])],
                "fu": int(h.get("fu") or 0),
                "han": han,
                "point": int(h.get("point_sum") or h.get("point_rong") or 0),
                "multi": len(hs) > 1,
                "delta": d.get("delta_scores"),
                "ura": [paipu.clean_tile(x) for x in (h.get("li_doras") or []) if x],
            }

    def run(self) -> "Replay":
        for a in self.actions:
            t = float(a.get("passed") or 0) / 1000.0
            if int(a.get("type") or 0) != 1:
                continue
            res = a.get("result") or {}
            name = str(res.get("name") or "").rsplit(".", 1)[-1]
            data = res.get("data") or {}
            fn = getattr(self, f"_on_{name}", None)
            if fn is None:
                continue
            n0 = len(self.decisions)
            fn(t, data)
            step = {"t": round(t, 3), "rec": name, "data": data, "st": self._snap()}
            if len(self.decisions) > n0:
                step["d"] = n0
            self.steps.append(step)
        return self


def build(path: str, me: int, advice: dict | None = None) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    p = Replay(doc, me).run()
    head = p.head or {}
    accs = head.get("accounts") or []
    used = {a.get("seat") for a in accs if isinstance(a.get("seat"), int)}
    players = []
    for i, acc in enumerate(accs):
        seat = acc.get("seat")
        if not isinstance(seat, int):
            seat = next(s for s in range(4) if s not in used)
            used.add(seat)
        players.append({"name": acc.get("nickname") or f"P{seat}",
                        "seat": seat,
                        "level": (acc.get("level") or {}).get("id")})
    players.sort(key=lambda x: x["seat"])
    out = {
        "meta": {
            "uuid": head.get("uuid"),
            "me": me,
            "players": players,
            "start_time": p.start_time,
            "warnings": p.warnings,
        },
        "steps": p.steps,
    }
    if advice:
        dec = advice.get("decisions") or {}
        for st in out["steps"]:
            k = st.get("d")
            if k is not None and str(k) in dec:
                st["adv"] = dec[str(k)]
        out["advice_stats"] = advice.get("stats")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paipu")
    ap.add_argument("--me", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    data = build(a.paipu, a.me)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"[replay] {len(data['steps'])} steps, {len(text)/1e6:.2f} MB → {a.out}")
    else:
        print(len(data["steps"]), len(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
