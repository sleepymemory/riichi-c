#!/usr/bin/env python3
"""汇总 Round1/2/3 各臂评测结果，输出 markdown 表与差值。"""
import glob
import json
import os

BASE = {"name": "baseline(bc9m_cycle0)", "avg_rank": 2.5306, "avg_pt": -1.616, "counted": 1504}


def load_all():
    out = {}
    for f in glob.glob("build/arm_eval/*/result.json"):
        d = json.load(open(f))
        out[d["name"]] = d
    out["baseline"] = BASE
    return out


def main():
    res = load_all()
    rows = []
    for name, d in res.items():
        rows.append((name, d.get("counted", d.get("games")), d["avg_rank"], d["avg_pt"],
                     d["avg_rank"] - BASE["avg_rank"], d["avg_pt"] - BASE["avg_pt"]))
    rows.sort(key=lambda r: r[2])
    print("| 实验 | 局数 | avg_rank | avg_pt | Δrank | Δpt |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:.3f} | {r[3]:.1f} | {r[4]:+.3f} | {r[5]:+.1f} |")
    if os.path.exists("build/round1.log"):
        pass


if __name__ == "__main__":
    main()
