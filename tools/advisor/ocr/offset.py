"""用「画面识别 + 牌谱重放」自校准截图时间与牌谱时间的偏移。

约定：一个屏幕状态对应牌谱里的绝对时间 `state_abs`；帧的采集时间戳是 `ts`。
定义 delta = state_abs - ts。调用方拿到 delta 后，任意帧的牌谱状态 = state_at(snaps, ts + delta)。

做法：
1. 对帧做一次轻量识别（局数/余牌/四家点数/四家河长/手牌），只用 CNN 一次前向；
2. 在 [-MAX_SHIFT, +MAX_SHIFT] 上以 0.1s 步长搜 delta，
   打分 = 手牌多重集重合度 + 0.5*余牌一致 + 0.25*点数全等 + 0.25*河长全等，按帧平均；
3. 置信度 = 最优分 / 次优峰（间隔 >1s）的差值、手牌全等的帧比例。

不需要牌谱 offset 先验，也不依赖 sidecar auto。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools.advisor.ocr import layout as L
from tools.advisor.ocr import paipu_state
from tools.advisor.ocr.glyphs import GlyphOCR
from tools.advisor.ocr.tiles import CLASSES

KIND_INDEX = {c: i for i, c in enumerate(CLASSES)}
BASE = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}


def counts34(tiles) -> np.ndarray:
    v = np.zeros(len(CLASSES), dtype=np.float32)
    for t in tiles or []:
        t = BASE.get(t, t)
        i = KIND_INDEX.get(t)
        if i is not None:
            v[i] += 1
    return v


def frame_obs(sess: Path, step: int = 1, limit: int = 0):
    """逐帧取观测（跳过无桌面的帧）。"""
    from tools.advisor.ocr.expand_dataset import load_session
    from tools.advisor.recognize import Recognizer

    frames = load_session(sess)
    if step > 1:
        frames = frames[::step]
    if limit:
        frames = frames[:limit]
    ocr = GlyphOCR()
    rec = Recognizer()
    out = []
    for i, (name, ts, imgp) in enumerate(frames):
        try:
            rgb = np.asarray(L.norm_image(Image.open(imgp).convert("RGB")))
            info = ocr.read_all(rgb)
            if info.get("kyoku") is None or info.get("wall_left") is None:
                continue
            r = rec.recognize(rgb)
            hand = [t for t in r["hand"] if t]
            if not hand:
                continue
            out.append({
                "name": name, "ts": ts, "kyoku": int(info["kyoku"]),
                "wall": int(info["wall_left"]), "scores": info["scores"],
                "hand": counts34(hand), "hand_n": len(hand),
                "rivers": [len(v) for v in r["rivers"].values()],
            })
        except Exception:
            continue
        if (i + 1) % 200 == 0:
            print(f"  obs {i+1}/{len(frames)} kept={len(out)}", flush=True)
    return out


def estimate(obs, snaps, max_shift: float = 30.0, step: float = 0.1, refine: float = 0.01):
    if not obs:
        return {"delta": 0.0, "confidence": 0.0, "n_frames": 0, "n_states": len(snaps)}
    at = np.array([s["abs_t"] for s in snaps], dtype=np.float64)
    ky = np.array([s["state"]["kyoku"] for s in snaps])
    wall = np.array([s["state"]["wall_left"] for s in snaps])
    sc = np.array([s["state"]["scores"] for s in snaps], dtype=np.int32)
    holes = [s["state"].get("river_holes") or [[], [], [], []] for s in snaps]
    rc = np.array([[len(s["state"]["rivers"][i]) - len(holes[j][i]) for i in range(4)]
                   for j, s in enumerate(snaps)], dtype=np.int32)
    hs = np.stack([counts34(s["state"]["hand"]) for s in snaps]).astype(np.float32)
    hs_n = hs.sum(1)

    f_ts = np.array([o["ts"] for o in obs], dtype=np.float64)
    f_ky = np.array([o["kyoku"] for o in obs])
    f_wall = np.array([o["wall"] for o in obs])
    f_hand = np.stack([o["hand"] for o in obs])
    f_hn = np.array([o["hand_n"] for o in obs], dtype=np.float32)
    f_sc = np.array([o["scores"] for o in obs], dtype=np.int32)
    f_rc = np.array([o["rivers"] for o in obs], dtype=np.int32)

    deltas = np.arange(-max_shift, max_shift + 1e-9, step)
    scores = np.zeros(len(deltas), dtype=np.float64)
    for k, d in enumerate(deltas):
        idx = np.searchsorted(at, f_ts + d, side="right") - 1
        ok = idx >= 0
        idx = np.clip(idx, 0, len(at) - 1)
        same_k = ok & (ky[idx] == f_ky)
        wall_m = same_k & (wall[idx] == f_wall)
        sc_m = same_k & np.all(sc[idx] == f_sc, axis=1)
        rc_m = same_k & np.all(rc[idx] == f_rc, axis=1)
        ov = np.minimum(hs[idx], f_hand).sum(1) / np.maximum(np.maximum(hs_n[idx], f_hn), 1)
        exact = (np.minimum(hs[idx], f_hand).sum(1) == np.maximum(hs_n[idx], f_hn)) & same_k
        scores[k] = np.mean(0.6 * exact + 1.0 * wall_m + 0.4 * sc_m + 0.4 * rc_m
                            + 0.2 * np.where(same_k, ov, 0.0))

    k_best = int(np.argmax(scores))
    best = float(scores[k_best])
    d0 = float(deltas[k_best])
    # 用更细步长在 ±0.3s 内 refine
    fine = np.arange(d0 - 0.3, d0 + 0.3 + 1e-9, refine)
    if len(fine) > 1:
        sc2 = np.zeros(len(fine))
        for k, d in enumerate(fine):
            idx = np.searchsorted(at, f_ts + d, side="right") - 1
            ok = idx >= 0
            idx = np.clip(idx, 0, len(at) - 1)
            same_k = ok & (ky[idx] == f_ky)
            ov = np.minimum(hs[idx], f_hand).sum(1) / np.maximum(np.maximum(hs_n[idx], f_hn), 1)
            exact = (np.minimum(hs[idx], f_hand).sum(1) == np.maximum(hs_n[idx], f_hn)) & same_k
            wall_m = same_k & (wall[idx] == f_wall)
            sc_m = same_k & np.all(sc[idx] == f_sc, axis=1)
            rc_m = same_k & np.all(rc[idx] == f_rc, axis=1)
            sc2[k] = np.mean(0.6 * exact + 1.0 * wall_m + 0.4 * sc_m + 0.4 * rc_m
                             + 0.2 * np.where(same_k, ov, 0.0))
        j = int(np.argmax(sc2))
        if sc2[j] >= best:
            d0, best = float(fine[j]), float(sc2[j])
    # 次优峰（间隔 > 1s）用于置信度
    far = np.abs(deltas - d0) > 1.0
    second = float(scores[far].max()) if far.any() else 0.0
    # 最优 delta 下，手牌多重集完全一致的帧比例
    idx = np.searchsorted(at, f_ts + d0, side="right") - 1
    ok = idx >= 0
    idx = np.clip(idx, 0, len(at) - 1)
    exact = (np.minimum(hs[idx], f_hand).sum(1) == np.maximum(hs_n[idx], f_hn)) & ok
    return {
        "delta": round(d0, 3),
        "confidence": round(float(np.clip((best - second) * 2.0, 0.0, 1.0)), 3),
        "score": round(best, 4),
        "second": round(second, 4),
        "hand_exact_ratio": round(float(exact.mean()), 3),
        "n_frames": len(obs),
        "n_states": int(len(snaps)),
    }


def estimate_session(sess, paipu_path: str, seat: int = 3, step: int = 1,
                     max_shift: float = 30.0, limit: int = 0):
    snaps = paipu_state.snapshots(paipu_path, seat, None)
    obs = frame_obs(Path(sess), step=step, limit=limit)
    return estimate(obs, snaps, max_shift=max_shift)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="用识别结果自校准截图/牌谱偏移")
    ap.add_argument("--session", required=True)
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--seat", type=int, default=3)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max-shift", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    r = estimate_session(args.session, args.paipu, args.seat, args.step,
                         args.max_shift, args.limit)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
