#!/usr/bin/env python3
"""合并 build/vs500/<name>/logs/p*/result.json。"""
import glob, json, os

rows = []
for d in sorted(glob.glob("build/vs500/*/logs/p*/result.json")):
    name = d.split("/")[2]
    total = rows_name = None
    r = json.load(open(d))
    rows_name = name
    rows.append((rows_name, r))
agg = {}
for name, r in rows:
    a = agg.setdefault(name, {"rankings": [0, 0, 0, 0], "rank": 0.0, "pt": 0.0, "games": 0})
    for i, v in enumerate(r["rankings"]):
        a["rankings"][i] += v
    a["rank"] += r["avg_rank"] * r["games"]
    a["pt"] += r["avg_pt"] * r["games"]
    a["games"] += r["games"]
for name, a in agg.items():
    print(json.dumps({"model": name, "games": a["games"],
                      "rankings": a["rankings"],
                      "avg_rank": round(a["rank"] / a["games"], 4),
                      "avg_pt": round(a["pt"] / a["games"], 2)}, ensure_ascii=False))
