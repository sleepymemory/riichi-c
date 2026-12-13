"""并行预计算某会话所有帧的手牌预测（固定网格 + tiles_v1），带缓存。

多进程按帧分块，每个 worker 自建 CUDA 分类器；输出格式与 predict_hands 缓存一致。
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os

import numpy as np

from tools.advisor.ocr.grid import crop, detect_slots, frame_slots, is_supported, load_rgb
from tools.advisor.ocr.labels import canon


def _work(args):
    files, = args
    from tools.advisor.ocr.tiles import Classifier
    clf = Classifier()
    out = []
    for jp in files:
        meta = json.load(open(jp))
        name = os.path.basename(jp)[:-5]
        img = load_rgb(jp[:-5] + '.jpg')
        if not is_supported(img):
            out.append(dict(ts=float(meta['ts']), name=name, n=-1, pred=[], conf=[]))
            continue
        rs = detect_slots(img)
        n = len(rs)
        if n not in (13, 14):
            out.append(dict(ts=float(meta['ts']), name=name, n=n, pred=[], conf=[]))
            continue
        slots = frame_slots(img, n)
        if slots is None:
            out.append(dict(ts=float(meta['ts']), name=name, n=n, pred=[], conf=[]))
            continue
        names, prob, _ = clf.predict(np.stack([crop(img, s) for s in slots]))
        out.append(dict(ts=float(meta['ts']), name=name, n=n, pred=[canon(x) for x in names],
                        conf=[float(p.max()) for p in prob]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--t0', type=float, default=0)
    ap.add_argument('--t1', type=float, default=1e18)
    ap.add_argument('--chunk', type=int, default=80)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.session, 'frames', '*.json')))
    sel = []
    for jp in files:
        ts = json.load(open(jp))['ts']
        if a.t0 <= ts <= a.t1:
            sel.append(jp)
    print('frames', len(sel), 'of', len(files), flush=True)
    chunks = [(sel[i:i + a.chunk],) for i in range(0, len(sel), a.chunk)]
    out = []
    if a.workers <= 1:
        for c in chunks:
            out.extend(_work(c))
    else:
        with mp.get_context('spawn').Pool(a.workers) as pool:
            for i, part in enumerate(pool.imap_unordered(_work, chunks)):
                out.extend(part)
                if i % 10 == 0:
                    print('done chunks', i, '/', len(chunks), 'recs', len(out), flush=True)
    out.sort(key=lambda r: r['ts'])
    np.savez_compressed(
        a.out,
        names=np.array([r['name'] for r in out]),
        ts=np.array([r['ts'] for r in out]),
        n=np.array([r['n'] for r in out]),
        pred=np.array([r['pred'] for r in out], dtype=object),
        conf=np.array([r['conf'] for r in out], dtype=object),
    )
    print('saved', a.out, len(out), flush=True)


if __name__ == '__main__':
    main()
