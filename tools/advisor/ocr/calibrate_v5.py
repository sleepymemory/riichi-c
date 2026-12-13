"""按「决策通过率」校准每局 offset（粗扫 -> 细扫）。

与 calibrate.py 的区别：目标函数是经过整手 multiset + 摸牌位 + 动作牌校验的
dahai 决策通过率，而不是单帧 multiset 命中率，避免手牌长时间不变时的平台期。

用法：
  PYTHONPATH=. python3 tools/advisor/ocr/calibrate_v5.py \
      --session tools/advisor/data/sessions/ms2200 \
      --paipu tools/advisor/data/paipu/xxx.json --me 1 \
      --cache tools/advisor/data/ocr/pred_ms2200.npz \
      --coarse -6 26 1.0 --fine 1.5 0.1
"""
from __future__ import annotations

import argparse
import json

from tools.advisor.ocr.build_verified import build_one, load_game
from tools.advisor.ocr.predict_hands import predict_session


def score(g, paipu, me, off, recs, min_conf, max_per_window):
    r = build_one(None, paipu, me, off, recs, min_conf=min_conf,
                  max_per_window=max_per_window, game=g)
    rate = r['dec_ok'] / max(r['decisions'], 1)
    return dict(offset=round(float(off), 3), decisions=r['decisions'],
                decisions_candidate=r['decisions_candidate'],
                dec_ok=r['dec_ok'], rate=rate, crops=r['crops'],
                reasons=dict(r['reasons']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--paipu', required=True)
    ap.add_argument('--me', type=int, default=0)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--coarse', nargs=3, type=float, default=[-6.0, 26.0, 1.0],
                    metavar=('LO', 'HI', 'STEP'))
    ap.add_argument('--fine', nargs=2, type=float, default=[1.5, 0.1],
                    metavar=('SPAN', 'STEP'))
    ap.add_argument('--min-conf', type=float, default=0.30)
    ap.add_argument('--max-per-window', type=int, default=3)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cache = a.cache or f"tools/advisor/data/ocr/pred_{a.session.rstrip('/').split('/')[-1]}.npz"
    recs = predict_session(a.session, cache)
    g = load_game(a.paipu, a.me)
    lo, hi, step = a.coarse
    rows = []
    off = lo
    while off <= hi + 1e-9:
        rows.append(score(g, a.paipu, a.me, off, recs, a.min_conf, a.max_per_window))
        off += step
    best = max(rows, key=lambda r: (r['dec_ok'], r['rate'], r['crops']))
    span, fstep = a.fine
    fine = []
    o = best['offset'] - span
    while o <= best['offset'] + span + 1e-9:
        fine.append(score(g, a.paipu, a.me, o, recs, a.min_conf, a.max_per_window))
        o += fstep
    fbest = max(fine, key=lambda r: (r['dec_ok'], r['rate'], r['crops']))
    print(f"paipu={a.paipu} me={a.me}")
    print("coarse top:")
    for r in sorted(rows, key=lambda r: (-r['dec_ok'], -r['rate']))[:6]:
        print("  off=%+6.2f dec %3d/%3d (cand %3d) crops %5d" %
              (r['offset'], r['dec_ok'], r['decisions'], r['decisions_candidate'], r['crops']))
    print("fine top:")
    for r in sorted(fine, key=lambda r: (-r['dec_ok'], -r['rate']))[:6]:
        print("  off=%+6.2f dec %3d/%3d (cand %3d) crops %5d" %
              (r['offset'], r['dec_ok'], r['decisions'], r['decisions_candidate'], r['crops']))
    print("BEST off=%+.2f dec %d/%d rate=%.3f crops=%d reasons=%s" %
          (fbest['offset'], fbest['dec_ok'], fbest['decisions'], fbest['rate'],
           fbest['crops'], fbest['reasons']))
    if a.out:
        json.dump(dict(paipu=a.paipu, me=a.me, coarse=rows, fine=fine, best=fbest),
                  open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
