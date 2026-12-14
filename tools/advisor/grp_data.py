"""从 mjai 人类牌谱抽取 GRP（局间排名/分数预测）训练样本。

每局 = 从 start_game 到 end_game：
  - 每个 start_kyoku 一行特征 [grand_kyoku, honba, kyotaku, s0..s3]（分数/25000）
  - 标签 = 最终名次排列（0 最好），由累计分数决定
  - 输出 X: (N, L, 7) float32, lengths: (N,), perm: (N,) int64

用法：
  PYTHONPATH=. python3 -m tools.advisor.grp_data --out build/grp_data.npz --files 150000
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path("build/human_logs")
GRAND = {"E": 0, "S": 4, "W": 8, "N": 12}


def perm_of(scores) -> int | None:
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    rank = [0] * 4
    for r, p in enumerate(order):
        rank[p] = r
    return _perm_index(tuple(rank))


def _perm_index(p):
    from itertools import permutations
    for i, q in enumerate(permutations(range(4))):
        if q == p:
            return i
    return -1


def parse(path: Path):
    try:
        txt = gzip.open(path, "rt", encoding="utf-8").read()
    except OSError:
        return None
    rows, scores, started = [], [25000] * 4, False
    acc = [0, 0, 0, 0]
    for line in txt.splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = e.get("type")
        if t == "start_kyoku":
            started = True
            scores = [int(x) for x in e.get("scores") or scores]
            g = GRAND.get(e.get("bakaze"), 0) + int(e.get("kyoku", 1)) - 1
            rows.append([g, int(e.get("honba", 0)), int(e.get("kyotaku", 0)),
                         int(e.get("oya", 0))] + [s / 25000.0 for s in scores])
        elif t in ("hora", "ryukyoku"):
            d = e.get("deltas")
            if d:
                acc = [acc[i] + int(d[i]) for i in range(4)]
        elif t == "end_game" and started and rows:
            final = [scores[i] + acc[i] for i in range(4)]
            return rows, perm_of(final)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/grp_data.npz")
    ap.add_argument("--files", type=int, default=150000)
    ap.add_argument("--max-len", type=int, default=16)
    a = ap.parse_args(argv)

    files = []
    for d in sorted(ROOT.iterdir()):
        if d.is_dir():
            files.extend(d.glob("*.json.gz"))
            if len(files) >= a.files:
                break
    files = files[: a.files]

    rng = np.random.default_rng(0)
    X, L, P = [], [], []
    for k, f in enumerate(files):
        r = parse(f)
        if not r:
            continue
        rows, perm = r
        rows = rows[: a.max_len]
        Lg = len(rows)
        ks = {1, Lg}
        while len(ks) < min(4, Lg):
            ks.add(int(rng.integers(1, Lg + 1)))
        for kk in sorted(ks):
            X.append(np.asarray(rows[:kk], dtype=np.float32))
            L.append(kk)
            P.append(perm)
        if k and k % 20000 == 0:
            print(f"{k}/{len(files)} games={len(X)}", flush=True)
    n = len(X)
    L = np.asarray(L, dtype=np.int64)
    Xp = np.zeros((n, a.max_len, 8), dtype=np.float32)
    for i, x in enumerate(X):
        Xp[i, : len(x)] = x
    np.savez_compressed(a.out, X=Xp, L=L, P=np.asarray(P, dtype=np.int64))
    print(f"saved {a.out} games={n} avg_len={L.mean():.2f}")


if __name__ == "__main__":
    main()
