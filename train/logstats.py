"""对一批 mjai 日志做简单统计（策略行为对比用）。

用法：python3 -m train.logstats build/student_logs build/teacher_logs
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import Counter


def stats(path: str):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        evs = [json.loads(line) for line in f if line.strip()]
    c = Counter(e["type"] for e in evs)
    games = c.get("end_game", 0) or 1
    kyoku = c.get("start_kyoku", 0) or 1
    ron = tsumo = 0
    scores = [25000] * 4
    for e in evs:
        t = e["type"]
        if t in ("hora", "ryukyoku"):
            d = e.get("deltas")
            if d and len(d) == 4:
                scores = [a + int(x) for a, x in zip(scores, d)]
        if t == "hora":
            if e["actor"] == e["target"]:
                tsumo += 1
            else:
                ron += 1
    return {
        "games": games,
        "kyoku": kyoku,
        "events": len(evs),
        "dahai": c.get("dahai", 0),
        "tsumo": c.get("tsumo", 0),
        "chi": c.get("chi", 0),
        "pon": c.get("pon", 0),
        "daiminkan": c.get("daiminkan", 0),
        "ankan": c.get("ankan", 0),
        "kakan": c.get("kakan", 0),
        "reach": c.get("reach", 0),
        "reach_accepted": c.get("reach_accepted", 0),
        "hora": c.get("hora", 0),
        "ron": ron,
        "tsumo_agari": tsumo,
        "ryukyoku": c.get("ryukyoku", 0),
        "scores": scores,
    }


def summarize(d: str, limit: int | None = None):
    names = sorted(n for n in os.listdir(d) if n.endswith(".json.gz"))
    if limit:
        names = names[:limit]
    agg = Counter()
    games = kyoku = 0
    evs = 0
    for n in names:
        s = stats(os.path.join(d, n))
        games += s["games"]
        kyoku += s["kyoku"]
        evs += s["events"]
        for k in ("dahai", "tsumo", "chi", "pon", "daiminkan", "ankan", "kakan",
                  "reach", "hora", "ron", "tsumo_agari", "ryukyoku"):
            agg[k] += s[k]
    print(f"{d}: files={len(names)} games={games} kyoku={kyoku}")
    if not games:
        return
    print(f"  per game : events={evs/games:.0f} dahai={agg['dahai']/games:.1f} "
          f"reach={agg['reach']/games:.2f} chi={agg['chi']/games:.2f} "
          f"pon={agg['pon']/games:.2f} "
          f"kan={(agg['daiminkan']+agg['ankan']+agg['kakan'])/games:.2f}")
    print(f"  per game : hora={agg['hora']/games:.2f} "
          f"(ron={agg['ron']/games:.2f} tsumo={agg['tsumo_agari']/games:.2f}) "
          f"ryukyoku={agg['ryukyoku']/games:.2f}")
    print(f"  per kyoku: hora={agg['hora']/kyoku:.3f} reach={agg['reach']/kyoku:.3f} "
          f"chi={agg['chi']/kyoku:.2f} pon={agg['pon']/kyoku:.2f} "
          f"kan={(agg['daiminkan']+agg['ankan']+agg['kakan'])/kyoku:.3f} "
          f"ryukyoku={agg['ryukyoku']/kyoku:.3f}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        summarize(d, limit=int(os.environ.get("LIMIT", "0")) or None)
