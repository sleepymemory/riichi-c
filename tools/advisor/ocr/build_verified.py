"""可信手牌数据集：固定网格 + 牌谱决策对齐 + 整手 multiset 校验。

与旧 build_dataset.py 的区别：
  - 切图走固定网格（grid.frame_slots），检测到的亮边只用于校验张数/取牌顶 y；
  - 标签 = 雀魂屏幕顺序（13 张 sorted；14 张 sorted(hand[:-1])+[drawn]；
    庄家起手 14 张 = sorted(hand)，最后一张在右侧独立槽）；
  - 每个候选帧要求：张数一致、tiles_v1 整手 multiset 与牌谱完全一致、
    摸牌位/动作牌校验通过；不满足的帧丢弃并记原因。

输出 npz：X(N,64,48,3) y(N) names(N) game(N) frame(N) slot(N) conf(N) kind(N)。
names 形如 "ms2024/f0222:2m"（game 前缀用于按局划分 train/val）。
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
from collections import Counter, defaultdict

import numpy as np

from tools.advisor import paipu
from tools.advisor.ocr.grid import crop, frame_slots, load_rgb
from tools.advisor.ocr.labels import CLS, canon, screen_labels, sort_key, fold
from tools.advisor.ocr.paipu_state import snapshots
from tools.advisor.ocr.predict_hands import predict_session


def labels_for(kind: str, hand: list[str]) -> list[str]:
    """屏幕显示顺序的标签。"""
    if len(hand) == 13:
        return sorted(hand, key=sort_key)
    if kind == 'RecordNewRound':
        return sorted(hand, key=sort_key)
    return sorted(hand[:-1], key=sort_key) + [hand[-1]]


def no_melds(st, me=0) -> bool:
    return not (st.get('melds') and me < len(st['melds']) and st['melds'][me])


def hand_of(st, me=0):
    if not no_melds(st, me):
        return None
    hand = [canon(t) for t in st['hand']]
    if len(hand) not in (13, 14):
        return None
    return hand


def _pick(items, k):
    if len(items) <= k:
        return items
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in idx]


def load_game(paipu_path, me):
    """解析牌谱一次，供多次 offset 扫描复用。"""
    res = paipu.load(paipu_path, me=me)
    decs = [d for d in res.result()['decisions'] if d['kind'] == 'dahai']
    snaps = snapshots(paipu_path, me=me)
    ab = [s['abs_t'] for s in snaps]
    t0, t1 = snaps[0]['abs_t'] - 20, snaps[-1]['abs_t'] + 20
    return dict(decs=decs, snaps=snaps, ab=ab, t0=t0, t1=t1)


def build_one(session_dir, paipu_path, me, offset, recs, min_conf=0.45,
              max_per_window=99, include13=True, game=None):
    g = game or load_game(paipu_path, me)
    decs, snaps, ab = g['decs'], g['snaps'], g['ab']
    t0, t1 = g['t0'], g['t1']
    recs = [r for r in recs if t0 <= r['ts'] <= t1]
    reasons = Counter()
    windows = []       # list of dict(labels, frames=[(rec,minconf)], kind)
    dec_ok = 0
    dec_total = 0
    dec_seen = 0
    for d in decs:
        if not no_melds(d['state'], me):
            reasons['meld_decision'] += 1
            continue
        hand = [canon(t) for t in d['state']['hand']]
        if len(hand) not in (13, 14):
            reasons['hand_len'] += 1
            continue
        i = bisect.bisect_left(ab, d['abs_t']) - 1
        if i < 0:
            reasons['no_prev'] += 1
            continue
        kind = snaps[i]['kind']
        lab = labels_for(kind, hand)
        start = (d['abs_t'] - 4.0) if len(lab) == 14 else snaps[i]['abs_t']
        if len(lab) == 14:
            start = max(start, snaps[i]['abs_t'])
        end = d['abs_t'] - 0.05
        cand = [r for r in recs if start + 0.20 <= r['ts'] + offset < end
                and r['n'] == len(lab)]
        dec_total += 1
        if cand:
            dec_seen += 1
        passed = []
        for r in cand:
            if Counter(map(fold, r['pred'])) != Counter(map(fold, lab)):
                reasons['multiset'] += 1
                continue
            if len(lab) == 14 and fold(r['pred'][-1]) != fold(lab[-1]):
                reasons['drawn'] += 1
                continue
            if d['action'] and canon(d['action']) not in r['pred']:
                reasons['action'] += 1
                continue
            if min(r['conf']) < min_conf:
                reasons['conf'] += 1
                continue
            passed.append((r, min(r['conf'])))
        if passed:
            dec_ok += 1
            windows.append(dict(labels=lab, kind='dahai14' if len(lab) == 14 else 'dahai13',
                                frames=_pick(passed, max_per_window)))
    if include13:
        # 每个自家打牌决策后：手牌回到 13 张，取该稳定窗口（不是所有中间状态，避免重复）
        done = set()
        for d in decs:
            if not no_melds(d['state'], me):
                continue
            j = bisect.bisect_left(ab, d['abs_t'])
            if j >= len(snaps):
                continue
            st13 = hand_of(snaps[j]['state'], me)
            if st13 is None or len(st13) != 13:
                continue
            lab = sorted(st13, key=sort_key)
            key = (snaps[j]['abs_t'], tuple(lab))
            if key in done:
                continue
            done.add(key)
            # 窗口延伸到下一次手牌变化（自家再摸牌/副露，或任何导致 13 张不再成立的事件）
            end = snaps[j]['abs_t'] + 3.0
            for k in range(j + 1, min(j + 15, len(snaps))):
                h = hand_of(snaps[k]['state'], me)
                if h is None or len(h) != 13:
                    end = snaps[k]['abs_t'] - 0.05
                    break
            cand = [r for r in recs if snaps[j]['abs_t'] + 0.20 <= r['ts'] + offset < end
                    and r['n'] == 13]
            good = []
            for r in cand:
                if Counter(map(fold, r['pred'])) != Counter(map(fold, lab)):
                    reasons['multiset13'] += 1
                    continue
                if min(r['conf']) < min_conf:
                    reasons['conf13'] += 1
                    continue
                good.append((r, min(r['conf'])))
            if good:
                windows.append(dict(labels=lab, kind='hand13',
                                    frames=_pick(good, max_per_window)))
    crops = sum(len(w['labels']) * len(w['frames']) for w in windows)
    return dict(windows=windows, reasons=reasons, decisions=dec_total,
                decisions_candidate=dec_seen, dec_ok=dec_ok, crops=crops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', default='tools/advisor/data/ocr/hand_v5.npz')
    ap.add_argument('--report', default='tools/advisor/data/ocr/hand_v5_report.json')
    ap.add_argument('--min-conf', type=float, default=0.45)
    ap.add_argument('--max-per-window', type=int, default=99)
    ap.add_argument('--no-13', action='store_true')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    X, y, names, games, frames, slots, confs, kinds = [], [], [], [], [], [], [], []
    report = []
    for item in cfg:
        sess = item['session']
        sess_name = item.get('tag') or os.path.basename(sess.rstrip('/'))
        cache = item.get('cache') or f'tools/advisor/data/ocr/pred_{sess_name}.npz'
        if not os.path.exists(cache):
            cache = f"tools/advisor/data/ocr/pred_{os.path.basename(sess.rstrip('/'))}.npz"
        recs = predict_session(sess, cache)
        res = build_one(sess, item['paipu'], item['me'], item['offset'], recs,
                        min_conf=a.min_conf, max_per_window=a.max_per_window,
                        include13=not a.no_13)
        frames_n = 0
        for w in res['windows']:
            for r, mn in w['frames']:
                img = load_rgb(os.path.join(sess, 'frames', r['name'] + '.jpg'))
                sl = frame_slots(img, len(w['labels']))
                if sl is None:
                    continue
                for k, s in enumerate(sl):
                    X.append(crop(img, s))
                    y.append(CLS[w['labels'][k]])
                    names.append(f"{sess_name}/{r['name']}:{w['labels'][k]}")
                    games.append(sess_name)
                    frames.append(r['name'])
                    slots.append(k)
                    confs.append(mn)
                    kinds.append(w['kind'])
                frames_n += 1
        rep = dict(session=sess_name, paipu=os.path.basename(item['paipu']), me=item['me'],
                   offset=item['offset'], decisions=res['decisions'],
                   decisions_passed=res['dec_ok'], frames=frames_n,
                   crops=res['crops'], reasons=dict(res['reasons']))
        report.append(rep)
        print(sess_name, 'me', item['me'], 'offset', item['offset'],
              'decisions %d/%d' % (res['dec_ok'], res['decisions']),
              'frames', frames_n, 'crops', res['crops'],
              'reasons', dict(res['reasons']), flush=True)
    X = np.stack(X).astype(np.uint8)
    np.savez_compressed(a.out, X=X, y=np.array(y, np.int64),
                        names=np.array(names), game=np.array(games),
                        frame=np.array(frames), slot=np.array(slots, np.int32),
                        conf=np.array(confs, np.float32), kind=np.array(kinds))
    json.dump(report, open(a.report, 'w'), ensure_ascii=False, indent=2)
    print('saved', a.out, X.shape, 'report', a.report)


if __name__ == '__main__':
    main()
