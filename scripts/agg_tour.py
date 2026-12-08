#!/usr/bin/env python3
"""汇总 build/tour_riichippo/*.part*.log 的最终 JSON 行。"""
import ast, glob, json, os, re, sys

root = sys.argv[1] if len(sys.argv) > 1 else "build/tour_riichippo"
models = {}
for f in sorted(glob.glob(os.path.join(root, "*.part*.log"))):
    name = re.sub(r"\.part\d+\.log$", "", os.path.basename(f))
    last = None
    for line in open(f, errors="replace"):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                try:
                    last = ast.literal_eval(line)
                except (ValueError, SyntaxError):
                    pass
    if not last:
        continue
    m = models.setdefault(name, {"games": 0, "rank": 0.0, "score": 0.0,
                                 "parts": 0, "unmatched": 0})
    m["games"] += last.get("games", 0)
    m["rank"] += last.get("avg_rank", 0) * last.get("games", 0)
    m["score"] += last.get("avg_score", 0) * last.get("games", 0)
    m["unmatched"] += last.get("unmatched", 0)
    m["parts"] += 1

rows = []
for name, m in models.items():
    if not m["games"]:
        continue
    rows.append({
        "model": name, "parts": m["parts"], "games": m["games"],
        "avg_rank": round(m["rank"] / m["games"], 4),
        "avg_score": round(m["score"] / m["games"], 1),
        "unmatched": m["unmatched"],
    })
rows.sort(key=lambda r: r["avg_rank"])
print(json.dumps(rows, ensure_ascii=False, indent=1))
