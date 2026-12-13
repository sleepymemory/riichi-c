"""用固定网格 + tiles_v1 的整手 multiset 命中率校准每局时间 offset。

用法：
  PYTHONPATH=. python3 tools/advisor/ocr/calibrate.py \
      --session tools/advisor/data/sessions/ms2024 \
      --paipu tools/advisor/data/paipu/xxx.json --me 0
"""
from __future__ import annotations

import argparse
import bisect
import json
from collections import Counter, defaultdict

import numpy as np

from tools.advisor.ocr.labels import canon
from tools.advisor.ocr.paipu_state import snapshots
from tools.advisor.ocr.predict_hands import predict_session, valid


def hand_of(st):
    """状态里自家 13/14 张手牌；有副露则返回 None。"""
    if st.get('melds') and st['melds'][0]:
        return None
    hand = [canon(t) for t in st['hand']]
    if len(hand) not in (13, 14):
        return None
    return hand


def game_window(snaps, pad=30.0):
    return snaps[0]['abs_t'] - pad, snaps[-1]['abs_t'] + pad


def sweep(snaps, recs, lo=-16.0, hi=16.0, step=0.25):
    ab = [s['abs_t'] for s in snaps]
    t0, t1 = game_window(snaps)
    cand = [r for r in recs if valid(r) and t0 <= r['ts'] <= t1]
    rows = []
    best = None
    for off in np.arange(lo, hi + 1e-9, step):
        n = ok = 0
        for r in cand:
            i = bisect.bisect_right(ab, r['ts'] + off) - 1
            if i < 0:
                continue
            hand = hand_of(snaps[i]['state'])
            if hand is None or len(hand) != r['n']:
                continue
            n += 1
            if Counter(r['pred']) == Counter(hand):
                ok += 1
        rows.append((float(off), n, ok, ok / n if n else 0.0))
        if best is None or (ok, ok / max(n, 1)) > (best[2], best[3]):
            best = (float(off), n, ok, ok / max(n, 1))
    return cand, rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--paipu', required=True)
    ap.add_argument('--me', type=int, default=0)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--lo', type=float, default=-16.0)
    ap.add_argument('--hi', type=float, default=16.0)
    ap.add_argument('--step', type=float, default=0.25)
    a = ap.parse_args()
    cache = a.cache or f"tools/advisor/data/ocr/pred_{a.session.rstrip('/').split('/')[-1]}.npz"
    recs = predict_session(a.session, cache)
    snaps = snapshots(a.paipu, me=a.me)
    cand, rows, best = sweep(snaps, recs, a.lo, a.hi, a.step)
    rows.sort(key=lambda r: (-r[3], -r[2]))
    print(f'paipu={a.paipu} me={a.me} 候选帧={len(cand)}')
    print('best offset=%.2f  frames=%d hit=%d rate=%.3f' % best)
    print('top offsets:')
    for off, n, ok, rate in rows[:12]:
        print('  off=%+6.2f n=%4d hit=%4d rate=%.3f' % (off, n, ok, rate))


if __name__ == '__main__':
    main()
