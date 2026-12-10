#!/usr/bin/env python3
"""汇总所有实验臂：独立 SE + 相对 baseline 的配对差。

用法: python3 scripts/agg_all.py [--ref build/arm_eval/baseline_c2] [--out build/summary_all.md]
"""
import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from paired_rank import game_stats  # noqa: E402


def load_result(d):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p):
        return None
    x = json.load(open(p))
    if "avg_rank" not in x:
        return None
    return x


def indep_se(stats):
    v = [s[0] for s in stats.values()]
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    return m, sd / math.sqrt(n), n


def paired(ref, arm):
    a, b = game_stats(ref), game_stats(arm)
    ks = sorted(set(a) & set(b))
    if len(ks) < 100:
        return None
    d = [a[k][0] - b[k][0] for k in ks]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    return m, sd / math.sqrt(n), m / (sd / math.sqrt(n)), n


def find_ref(d, cands=("build/arm_eval/baseline_c2", "build/arm_eval/baseline_bc9m")):
    for c in cands:
        if c == d or not os.path.isdir(c):
            continue
        a, b = game_stats(c), game_stats(d)
        if len(set(a) & set(b)) >= 100:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="build/arm_eval/baseline_c2")
    ap.add_argument("--out", default="build/summary_all.md")
    a = ap.parse_args()

    dirs = sorted(set(glob.glob("build/arm_eval/*") + glob.glob("build/arm_eval_eval/*")))
    rows = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        r = load_result(d)
        if not r:
            continue
        name = os.path.basename(d)
        stats = game_stats(d)
        if not stats:
            continue
        mean, se, n = indep_se(stats)
        ref = find_ref(d)
        p = paired(ref, d) if ref else None
        rows.append((name, mean, se, n, p))
    # 按文件名里的阶段粗排：baseline -> control -> R1 -> R2 -> c2 -> R3
    def order(row):
        n = row[0]
        stage = 0
        for i, key in enumerate(["baseline", "control", "weighted", "filtered", "aux", "point", "combo", "long", "data"]):
            if key in n:
                stage = i
                break
        return (0 if "_c2" not in n else 50, stage, n)

    rows.sort(key=order)
    lines = ["# 实验汇总（自动生成）\n",
             "| 实验臂 | 局数 | avg_rank | ±SE(独立) | vs baseline: Δ | ±SE(配对) | t |",
             "|---|---|---|---|---|---|---|"]
    for name, mean, se, n, p in rows:
        if p:
            lines.append(f"| {name} | {n} | {mean:.4f} | {se:.4f} | {p[0]:+.4f} | {p[1]:.4f} | {p[2]:+.2f} |")
        else:
            lines.append(f"| {name} | {n} | {mean:.4f} | {se:.4f} | — | — | — |")
    # pooled：只汇总“偏向赢家”的干预臂（weighted/filtered0/point_*/combo/long），分组加权
    emphasis = ("weighted", "filtered0", "point_", "combo", "long_")
    for tag, label in (("", "1500 局"), ("_c2", "4000 局")):
        ps = [(m, se, n) for name, _, _, _, p in rows if p for m, se, t, n in [p]
              if any(k in name for k in emphasis) and (("_c2" in name) if tag == "_c2" else ("_c2" not in name))]
        if len(ps) > 1:
            w = [1.0 / (se * se) for _, se, _ in ps]
            pooled = sum(m * wi for (m, _, _), wi in zip(ps, w)) / sum(w)
            pse = math.sqrt(1.0 / sum(w))
            lines.append(f"| **pooled {label} ({len(ps)} 臂)** | — | — | — | {pooled:+.4f} | {pse:.4f} | {pooled/pse:+.2f} |")
    txt = "\n".join(lines)
    open(a.out, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
