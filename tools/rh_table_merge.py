#!/usr/bin/env python3
"""Merge rh_table.py summary.json files (multiple shards) into one summary."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="shard output dirs each containing summary.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    by_engine = collections.defaultdict(lambda: {"games": 0, "rank_sum": 0.0, "score_sum": 0.0,
                                                 "ranks": collections.Counter()})
    total_games = 0
    for d in args.dirs:
        p = os.path.join(d, "summary.json")
        if not os.path.exists(p):
            print(f"missing {p}", file=sys.stderr)
            continue
        s = json.load(open(p))
        total_games += s.get("games", 0)
        for label, st in s.get("by_engine", {}).items():
            e = by_engine[label]
            n = st.get("games", 0)
            e["games"] += n
            e["rank_sum"] += st.get("avg_rank", 0.0) * n
            e["score_sum"] += st.get("avg_score", 0.0) * n
            for r in ("1", "2", "3", "4"):
                c = st.get("ranks", {}).get(r)
                if c is None:
                    c = round(st.get("rank_rate", {}).get(r, 0.0) * n)
                e["ranks"][r] += int(c)
    out = {"games": total_games, "by_engine": {}}
    for label, e in by_engine.items():
        n = e["games"] or 1
        out["by_engine"][label] = {
            "games": e["games"],
            "avg_rank": round(e["rank_sum"] / n, 3),
            "avg_score": round(e["score_sum"] / n, 1),
            "ranks": {r: e["ranks"].get(r, 0) for r in ("1", "2", "3", "4")},
            "rank_rate": {r: round(e["ranks"].get(r, 0) / n, 4) for r in ("1", "2", "3", "4")},
        }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
