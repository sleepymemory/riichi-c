"""截图帧与对局牌谱时间轴的对齐。

输入：
- 牌谱决策点（paipu.py 输出，带绝对时间 abs_t）；
- 会话帧（session 目录，每帧 sidecar 里有 ts = 截图时的 unix 秒）。

做法：
- 帧时间戳是「截图发生」的墙上时钟，牌谱 passed 是「服务端记录动作」的相对时间，
  两者只差一个固定偏移（实时打牌时），所以估一个 offset 让事件时间落在最近帧上；
- 偏移用高斯核打分（σ≈0.8s），先全局粗搜（覆盖录播回放的大偏移），
  再逐局在上一局偏移附近细搜（吸收局间暂停）；
- 每个决策点取「事件时间之前最近的一帧」作为决策前状态。

只依赖 numpy，不做图像识别。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tools.advisor import session


def load_frames(sess: str | Path) -> list[tuple[int, float]]:
    """返回 [(frame_idx, ts)]，按帧号排序。"""
    sess = Path(sess)
    out: list[tuple[int, float]] = []
    for idx in session.list_frames(sess):
        try:
            ts = float(session.load_sidecar(sess, idx).get("ts") or 0)
        except (OSError, json.JSONDecodeError):
            continue
        if ts > 0:
            out.append((idx, ts))
    out.sort()
    return out


def _score(dec_abs: np.ndarray, frames: np.ndarray, offsets: np.ndarray, sigma: float) -> np.ndarray:
    """对每个 offset 计算平均高斯命中分（越接近 1 越好）。"""
    if len(frames) == 1:
        d = np.abs(dec_abs[:, None] + offsets[None, :] - frames[0])
        return np.exp(-0.5 * (d / sigma) ** 2).mean(axis=0)
    e = dec_abs[:, None] + offsets[None, :]          # (D, K)
    i = np.clip(np.searchsorted(frames, e), 1, len(frames) - 1)
    left = frames[i - 1]
    right = frames[i]
    d = np.minimum(np.abs(e - left), np.abs(e - right))
    return np.exp(-0.5 * (d / sigma) ** 2).mean(axis=0)


def search_offset(dec_abs: list[float], frame_ts: list[float],
                  lo: float, hi: float, sigma: float = 0.8) -> tuple[float, float]:
    """在 [lo, hi] 里找让事件最贴近帧的偏移；返回 (offset, score)。"""
    if not dec_abs or not frame_ts:
        return 0.0, 0.0
    dec = np.asarray(dec_abs, dtype=np.float64)
    frames = np.asarray(sorted(frame_ts), dtype=np.float64)
    coarse = np.arange(lo, hi + 1e-9, 2.0)
    if len(coarse) == 0:
        coarse = np.array([lo])
    s = _score(dec, frames, coarse, sigma)
    best = float(coarse[int(np.argmax(s))])
    fine = np.arange(best - 2.0, best + 2.0 + 1e-9, 0.05)
    s2 = _score(dec, frames, fine, sigma)
    # 帧够密时得分面是平的，argmax 会随便挑一个；平局取离 0 最近的偏移
    top = float(s2.max())
    cand = np.where(s2 >= top - 1e-9)[0]
    j = int(cand[np.argmin(np.abs(fine[cand]))])
    return float(fine[j]), float(s2[j])


def estimate_offsets(decisions: list[dict], frames: list[tuple[int, float]],
                     sigma: float = 0.8, spacing: float = 120.0,
                     lo: float = -30.0, hi: float = 180.0) -> dict[int, dict]:
    """逐局估偏移；实时录屏默认在 [-30, +180]s 内搜（覆盖截图延迟/时钟偏差）。

    录播回放等场景可传 lo/hi 放大范围（见 pipeline --wide）。平局取离 0 最近者。
    """
    by_kyoku: dict[int, list[float]] = {}
    for d in decisions:
        if d.get("abs_t"):
            by_kyoku.setdefault(int(d["kyoku"]), []).append(float(d["abs_t"]))
    ts = [t for _, t in frames]
    out: dict[int, dict] = {}
    prev = 0.0
    for k in sorted(by_kyoku):
        klo, khi = (prev - spacing, prev + spacing) if out else (lo, hi)
        klo, khi = max(klo, lo), min(khi, hi)
        off, score = search_offset(by_kyoku[k], ts, klo, khi, sigma)
        out[k] = {"offset": round(off, 3), "score": round(score, 4), "n": len(by_kyoku[k])}
        prev = off
    return out


def estimate_offset(sess: str | Path, discard_times: list[float],
                    strip: tuple[float, float, float, float] = (0.30, 0.70, 0.50, 0.63),
                    max_shift: float = 30.0) -> dict:
    """用「自家河牌区」的图像变化估帧时间戳相对牌谱绝对时间的偏移。

    每打出一张牌，自家河牌区会出现新牌（一次明显的像素变化）；取每个打牌时刻
    最近的河牌区变化帧，偏移 = 帧 ts - 事件 abs_t，用中位数抗漏检/误检。
    不需要 OCR，也能在时钟不同步（本机时钟偏慢/偏快）时自动校正。
    """
    from PIL import Image

    if not discard_times:
        return {"offset": 0.0, "n_match": 0, "n_events": 0, "ratio": 0.0, "spread": 0.0}
    lo, hi = min(discard_times) - 120.0, max(discard_times) + 120.0
    items: list[tuple[int, float, np.ndarray]] = []
    for idx in session.list_frames(sess):
        try:
            sc = session.load_sidecar(sess, idx)
        except (OSError, json.JSONDecodeError):
            continue
        ts = float(sc.get("ts") or 0)
        if ts < lo or ts > hi:
            continue
        try:
            im = Image.open(session.image_path(sess, idx))
            im.draft("L", (im.width // 5, im.height // 5))
            im = im.convert("L")
        except (OSError, ValueError):
            continue
        w, h = im.size
        box = (int(w * strip[0]), int(h * strip[2]), int(w * strip[1]), int(h * strip[3]))
        crop = im.crop(box).resize((256, 48))
        items.append((idx, ts, np.asarray(crop, dtype=np.float32)))
    if len(items) < 10:
        return {"offset": 0.0, "n_match": 0, "n_events": len(discard_times),
                "ratio": 0.0, "spread": 0.0}
    pts: list[tuple[float, float]] = []
    for a, b in zip(items, items[1:]):
        dt = b[1] - a[1]
        if 0.5 <= dt <= 30.0:
            pts.append((b[1], float(np.abs(b[2] - a[2]).mean())))
    if not pts:
        return {"offset": 0.0, "n_match": 0, "n_events": len(discard_times),
                "ratio": 0.0, "spread": 0.0}
    ts = np.asarray([p[0] for p in pts])
    dv = np.asarray([p[1] for p in pts])
    thr = max(float(dv.mean() + 1.5 * dv.std()), 2.0)
    peaks = ts[dv > thr]
    offs: list[float] = []
    for e in discard_times:
        if peaks.size == 0:
            break
        k = int(np.argmin(np.abs(peaks - e)))
        if abs(float(peaks[k]) - e) <= max_shift:
            offs.append(float(peaks[k]) - e)
    if not offs:
        return {"offset": 0.0, "n_match": 0, "n_events": len(discard_times),
                "ratio": 0.0, "spread": 0.0}
    off = float(np.median(offs))
    hit = [e for e in discard_times
           if peaks.size and np.min(np.abs(peaks - (e + off))) <= 1.2]
    resid = [o - off for o in offs]
    return {"offset": round(off, 3), "n_match": len(offs), "n_events": len(discard_times),
            "ratio": round(len(hit) / len(discard_times), 3),
            "spread": round(float(np.median(np.abs(resid))), 3)}


def assign(decisions: list[dict], frames: list[tuple[int, float]],
           offsets: dict[int, dict], lead: float = 0.10,
           max_gap: float = 8.0) -> list[dict]:
    """给每个决策点挑一帧（事件前最近的帧）。"""
    frames = sorted(frames)
    idxs = [i for i, _ in frames]
    ts = np.asarray([t for _, t in frames], dtype=np.float64)
    rows: list[dict] = []
    for d in decisions:
        abs_t = d.get("abs_t")
        if not abs_t:
            continue
        off = offsets.get(int(d["kyoku"]), {}).get("offset", 0.0)
        e = float(abs_t) + off
        cutoff = e - lead
        j = int(np.searchsorted(ts, cutoff, side="right")) - 1
        gap = None
        if j >= 0:
            gap = e - float(ts[j])
            if gap > max_gap:
                j = -1
                gap = None
        if j < 0:
            # 回退：事件之后 0.6s 内最近的一帧（截图/服务端时钟可能略晚）
            k = int(np.searchsorted(ts, e, side="left"))
            if k < len(ts) and float(ts[k]) - e <= 0.6:
                j = k
                gap = e - float(ts[k])
        if j < 0:
            rows.append({"decision": d, "frame": None, "gap": None, "conf": 0.0,
                         "offset": off})
            continue
        score = offsets.get(int(d["kyoku"]), {}).get("score", 0.0)
        if gap >= 0:
            conf = score * math.exp(-max(0.0, gap - 0.2) / 2.0)
        else:
            conf = score * math.exp(gap / 0.4)  # 帧在事件之后，按时间差惩罚
        rows.append({"decision": d, "frame": idxs[j], "gap": round(gap, 3),
                     "conf": round(conf, 3), "offset": off})
    return rows


def summary(rows: list[dict], offsets: dict[int, dict]) -> dict:
    hit = [r for r in rows if r["frame"] is not None]
    return {
        "n_decisions": len(rows),
        "n_matched": len(hit),
        "n_unmatched": len(rows) - len(hit),
        "mean_conf": round(float(np.mean([r["conf"] for r in hit])), 3) if hit else 0.0,
        "low_conf": [r["decision"]["t"] for r in hit if r["conf"] < 0.35][:20],
        "offsets": offsets,
    }
