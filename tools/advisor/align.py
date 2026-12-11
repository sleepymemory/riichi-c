"""截图帧与雀魂牌谱时间轴的对齐。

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
    j = int(np.argmax(s2))
    return float(fine[j]), float(s2[j])


def estimate_offsets(decisions: list[dict], frames: list[tuple[int, float]],
                     sigma: float = 0.8, spacing: float = 120.0) -> dict[int, dict]:
    """逐局估偏移；第一局大范围搜，之后在上一局附近搜。"""
    by_kyoku: dict[int, list[float]] = {}
    for d in decisions:
        if d.get("abs_t"):
            by_kyoku.setdefault(int(d["kyoku"]), []).append(float(d["abs_t"]))
    ts = [t for _, t in frames]
    out: dict[int, dict] = {}
    prev = 0.0
    for k in sorted(by_kyoku):
        lo, hi = (prev - spacing, prev + spacing) if out else (-3600.0, 3600.0)
        off, score = search_offset(by_kyoku[k], ts, lo, hi, sigma)
        out[k] = {"offset": round(off, 3), "score": round(score, 4), "n": len(by_kyoku[k])}
        prev = off
    return out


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
