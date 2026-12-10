#!/usr/bin/env python3
"""配对分析：同一 seed/局/座位下，两臂的 student 终局顺位差（配对 t 检验）。

每个文件是一个完整半庄（seed_idx_suffix），suffix 表示 student 的座位轮换。
student 的座位从 start_game.names 里解析。
用法: python3 scripts/paired_rank.py <dirA> <dirB>
"""
import glob
import gzip
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def game_stats(d):
    """返回 {(seed, idx, suffix): (rank, score)}。"""
    out = {}
    for f in glob.glob(os.path.join(ROOT, d, "p*", "*.json.gz")):
        m = re.match(r"(\d+)_(\d+)_([a-d])\.json\.gz$", os.path.basename(f))
        if not m:
            continue
        key = (int(m.group(1)), int(m.group(2)), m.group(3))
        sc = [25000] * 4
        seat = 0
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if '"names"' in line:
                    seat = json.loads(line)["names"].index("student")
                if '"deltas"' in line:
                    ev = json.loads(line)
                    ds = ev.get("deltas")
                    if ds and len(ds) == 4:
                        sc = [a + b for a, b in zip(sc, ds)]
        s = sc[seat]
        rank = 1 + sum(1 for i, v in enumerate(sc) if v > s or (v == s and i < seat))
        out[key] = (rank, s)
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    ga, gb = game_stats(a), game_stats(b)
    keys = sorted(set(ga) & set(gb))
    d = [ga[k][0] - gb[k][0] for k in keys]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    t = mean / se if se else 0.0
    ra = sum(ga[k][0] for k in keys) / n
    rb = sum(gb[k][0] for k in keys) / n
    wins = sum(1 for x in d if x < 0)
    loss = sum(1 for x in d if x > 0)
    print(f"{a} vs {b}: games={n}")
    print(f"  rank={ra:.4f} vs {rb:.4f}  (Δ={ra-rb:+.4f})")
    print(f"  paired rank diff (A-B)={mean:+.4f}  SE={se:.4f}  t={t:+.2f}  (负=A更好)")
    print(f"  A 胜/平/负 = {wins}/{n-wins-loss}/{loss}")


if __name__ == "__main__":
    main()
