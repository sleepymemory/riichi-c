"""固定网格 + tiles_v1 逐帧手牌预测，带缓存。供 offset 校准 / 建数据集用。"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter

import numpy as np

from tools.advisor.ocr.grid import crop, detect_slots, frame_slots, is_supported, load_rgb
from tools.advisor.ocr.labels import canon
from tools.advisor.ocr.tiles import Classifier


def frame_files(session_dir):
    return sorted(glob.glob(os.path.join(session_dir, 'frames', '*.json')))


def predict_session(session_dir, cache_path=None, clf=None, limit=None):
    """返回 list[dict(ts, name, n, pred, conf)]；n=检测到的亮边张数。"""
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        out = []
        for i in range(len(d['names'])):
            out.append(dict(ts=float(d['ts'][i]), name=str(d['names'][i]),
                            n=int(d['n'][i]), pred=[canon(x) for x in d['pred'][i]],
                            conf=[float(x) for x in d['conf'][i]]))
        return out
    clf = clf or Classifier()
    files = frame_files(session_dir)
    if limit:
        files = files[:limit]
    out = []
    for jp in files:
        meta = json.load(open(jp))
        img = load_rgb(jp[:-5] + '.jpg')
        if not is_supported(img):
            out.append(dict(ts=float(meta['ts']), name=os.path.basename(jp)[:-5],
                            n=-1, pred=[], conf=[]))
            continue
        rs = detect_slots(img)
        n = len(rs)
        if n not in (13, 14):
            out.append(dict(ts=float(meta['ts']), name=os.path.basename(jp)[:-5],
                            n=n, pred=[], conf=[]))
            continue
        slots = frame_slots(img, n)
        if slots is None:
            out.append(dict(ts=float(meta['ts']), name=os.path.basename(jp)[:-5],
                            n=n, pred=[], conf=[]))
            continue
        names, prob, _ = clf.predict(np.stack([crop(img, s) for s in slots]))
        out.append(dict(ts=float(meta['ts']), name=os.path.basename(jp)[:-5],
                        n=n, pred=[canon(x) for x in names],
                        conf=[float(p.max()) for p in prob]))
    if cache_path:
        np.savez_compressed(
            cache_path,
            names=np.array([r['name'] for r in out]),
            ts=np.array([r['ts'] for r in out]),
            n=np.array([r['n'] for r in out]),
            pred=np.array([r['pred'] for r in out], dtype=object),
            conf=np.array([r['conf'] for r in out], dtype=object),
        )
    return out


def valid(rec):
    return rec['n'] in (13, 14) and len(rec['pred']) == rec['n']
