"""批量校验：会话×牌谱配对，拟合 offset，跑端到端准确率。

PYTHONPATH=. python3 -m tools.advisor.ba
"""
from __future__ import annotations

import json
from pathlib import Path

from tools.advisor.live import eval_session

BASE = Path("tools/advisor/data")


def me_of(paipu_json: dict) -> int | None:
    for a in paipu_json["head"]["accounts"]:
        if a.get("account_id") == 19421607 or "里的神" in str(a.get("nickname") or ""):
            return a.get("seat")
    return None


def main():
    frames = {}
    for d in sorted((BASE / "sessions").glob("*/frames")):
        js = sorted(d.glob("*.json"))
        if not js:
            continue
        t0 = json.loads(js[0].read_text())["ts"]
        t1 = json.loads(js[-1].read_text())["ts"]
        frames[d.parent.name] = (t0, t1)

    rows = []
    for p in sorted((BASE / "paipu").glob("*.json")):
        if p.name.endswith(".advice.json"):
            continue
        js = json.loads(p.read_text())
        head = js["head"]
        me = me_of(js)
        if me is None:
            continue
        st = head["start_time"]
        en = head.get("end_time", st)
        sess = None
        for name, (t0, t1) in frames.items():
            if t0 <= st + 5 and t1 >= en - 5:
                sess = name
        if sess is None:
            continue
        best = None
        for off in (0, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20):
            r = eval_session(BASE / "sessions" / sess, p, me, off, stride=40,
                             limit=40, quiet=True)
            score = r["river_tile"] * 0.7 + r["river_cnt"] * 0.3
            if best is None or score > best[2]:
                best = (off, r, score)
        off = best[0]
        full = eval_session(BASE / "sessions" / sess, p, me, off, stride=10,
                            limit=200, quiet=True)
        rows.append((sess, p.stem[:20], me, off, full))
        print(
            f"{sess:7s} {p.stem[:18]} me={me} off={off:>4} "
            f"hand={full['hand']:.3f} river_tile={full['river_tile']:.3f} "
            f"river_cnt={full['river_cnt']:.3f} meld={full['meld']:.3f}",
            flush=True)
    if rows:
        n = len(rows)
        print("avg hand", round(sum(r[4]["hand"] for r in rows) / n, 3),
              "avg river_tile", round(sum(r[4]["river_tile"] for r in rows) / n, 3))


if __name__ == "__main__":
    main()
