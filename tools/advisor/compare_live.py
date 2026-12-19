#!/usr/bin/env python3
"""对比「悬浮窗实际显示的建议」与「牌谱回放阶段模型给出的候选」。

用法：
  python3 -m tools.advisor.compare_live \
      --paipu tools/advisor/data/paipu/xxx.json --me 3 \
      --live-jsonl tools/advisor/data/live/advice-2026-12-19.jsonl \
      --raw-dir /mnt/c/Users/Guoch/dsh_sessions/ms-2026-12-19-1523 \
      --out tools/advisor/data/live/compare.json

对齐：用牌谱决策的 abs_t 与会话帧/建议时间估偏移（同 pipeline.py）；
每个决策取「事件之前最近的一条悬浮窗记录」，如果该记录不是 advice/call
（即悬浮窗当时没有显示候选），记为 no_display，不拿旧建议凑数。
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
from pathlib import Path

from tools.advisor import align, paipu, suggest

CALL_KINDS = {"chi", "pon", "daiminkan", "ron"}
SELF_KINDS = {"dahai", "riichi", "ankan", "kakan", "tsumo"}


def _frame_ts_from_name(name: str) -> tuple[int, float] | None:
    if not (name.startswith("f") and name.endswith(".jpg")):
        return None
    stem = name[:-4].split("_", 1)
    if len(stem) < 2 or not stem[1].isdigit():
        return None
    try:
        return int(name[1:].split("_", 1)[0]), int(stem[1]) / 1000.0
    except ValueError:
        return None


def raw_frames(raw_dir: str | Path) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    with os.scandir(raw_dir) as it:
        for e in it:
            v = _frame_ts_from_name(e.name)
            if v is not None:
                out.append(v)
    out.sort()
    return out


def load_live(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    seen: set[tuple] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ms = r.get("frame_ms")
            if ms is None:
                continue
            key = (r.get("frame") or ms, r.get("status"))
            if key in seen:
                continue
            seen.add(key)
            status = r.get("status")
            action = None
            q = None
            if status == "advice":
                top = r.get("top") or []
                if top:
                    action, q = top[0][0], top[0][1]
            elif status == "call":
                sp = r.get("special") or []
                if sp:
                    action, q = sp[0][0], sp[0][1]
            rows.append({
                "frame_ms": int(ms),
                "frame_ts": float(ms) / 1000.0,
                "status": status,
                "frame": r.get("frame"),
                "action": action,
                "q": q,
                "state": r.get("state") or {},
            })
    rows.sort(key=lambda x: x["frame_ts"])
    return rows


def _candidate_dict(adv: dict, include_discard: bool) -> dict[str, float]:
    cands: dict[str, float] = {}

    def add(name, q):
        name = str(name)
        q = float(q)
        if name not in cands or q > cands[name]:
            cands[name] = q

    if include_discard:
        for name, q in (adv.get("qmap") or {}).items():
            add(name, q)
    for name, q in (adv.get("special") or []):
        add(name, q)
    return cands


def replay_candidates(eng, sess, d: dict) -> tuple[dict[str, float], bool]:
    kind = d.get("kind")
    st = dict(d.get("state") or {})
    call = kind in CALL_KINDS
    if call:
        st["phase"] = 3
    adv = suggest.suggest_state(eng, sess, st, top=5)
    include_discard = kind in SELF_KINDS
    cands = _candidate_dict(adv, include_discard)
    return cands, include_discard


def _top1(d: dict) -> tuple[str | None, float | None]:
    if not d:
        return None, None
    name, q = max(d.items(), key=lambda kv: kv[1])
    return name, q


def _find_matching_row(rows: list[dict], all_ts: list[float], e: float,
                       expect_status: str, max_gap: float) -> tuple[dict | None, float | None]:
    """Look backwards from e for the latest row in the required display mode."""
    j = bisect.bisect_right(all_ts, e) - 1
    while j >= 0:
        r = rows[j]
        g = e - r["frame_ts"]
        if g > max_gap:
            return None, None
        if r.get("status") == expect_status and r.get("action"):
            return r, g
        j -= 1
    return None, None


def estimate_live_offset(decisions: list[dict], rows: list[dict],
                         max_gap: float) -> float:
    """Estimate clock offset from the live log itself.

    A dense 2 fps frame list makes the image-based Gaussian alignment flat, so
    instead search for the offset that pairs the most decisions with a row in
    the matching overlay mode (advice for self-discard, call for calls).
    Ties prefer the smallest average display-to-decision gap, then offset near 0.
    """
    all_ts = [r["frame_ts"] for r in rows]
    items = []
    for d in decisions:
        kind = d.get("kind")
        if kind not in SELF_KINDS | CALL_KINDS or not d.get("abs_t"):
            continue
        expect = "call" if kind in CALL_KINDS else "advice"
        items.append((float(d["abs_t"]), expect))
    if not items or not rows:
        return 0.0
    best_key = None
    best_off = 0.0
    for k in range(-600, 601):
        off = k / 20.0
        matched = 0
        gap_sum = 0.0
        for t, expect in items:
            r, g = _find_matching_row(rows, all_ts, t + off, expect, max_gap)
            if r is not None and g is not None:
                matched += 1
                gap_sum += g
        key = (matched, -gap_sum, -abs(off))
        if best_key is None or key > best_key:
            best_key = key
            best_off = off
    return round(best_off, 2)


def compare(paipu_path: str, live_path: str, me: int, raw_dir: str | None,
            offset: float | None, max_gap: float) -> dict:
    doc = paipu.load(paipu_path, me, None).result()
    decisions = doc.get("decisions") or []
    rows = load_live(live_path)
    frames = raw_frames(raw_dir) if raw_dir else [(i, r["frame_ts"]) for i, r in enumerate(rows)]

    if offset is None:
        offset = estimate_live_offset(decisions, rows, max_gap)
    offsets = {k: {"offset": float(offset), "score": 1.0, "n": 0}
               for k in {int(d["kyoku"]) for d in decisions if d.get("abs_t")}}

    eng, sess = suggest.load()
    all_ts = [r["frame_ts"] for r in rows]
    out_rows: list[dict] = []
    stats = {
        "n_decisions": 0, "n_matched": 0, "n_no_display": 0,
        "n_no_action": 0, "n_no_candidates": 0,
        "top1": 0, "top3": 0, "top5": 0,
        "display_equals_actual": 0,
    }
    by_mode: dict[str, dict] = {}
    rank_dist: dict[str, int] = {}

    for i, d in enumerate(decisions):
        kind = d.get("kind")
        if kind not in SELF_KINDS | CALL_KINDS:
            continue
        if not d.get("abs_t"):
            continue
        stats["n_decisions"] += 1
        kyoku = int(d["kyoku"])
        off = float(offsets.get(kyoku, {}).get("offset", 0.0))
        e = float(d["abs_t"]) + off
        # 决策类型必须与悬浮窗当时的模式一致：自家打牌只对齐 advice，
        # 鸣牌窗口只对齐 call。否则会把「别家弃牌时的过/碰窗口」错配成自家打牌。
        expect_status = "call" if kind in CALL_KINDS else "advice"
        j = bisect.bisect_right(all_ts, e) - 1
        row = None
        gap = None
        while j >= 0:
            r = rows[j]
            g = e - r["frame_ts"]
            if g > max_gap:
                break
            if r.get("status") == expect_status and r.get("action"):
                row, gap = r, g
                break
            j -= 1
        if row is None:
            out_rows.append({"i": i, "t": d.get("t"), "kyoku": kyoku, "kind": kind,
                             "actual": d.get("action"), "status": "no_display",
                             "expect": expect_status,
                             "frame": rows[bisect.bisect_right(all_ts, e) - 1].get("frame")
                             if bisect.bisect_right(all_ts, e) - 1 >= 0 else None,
                             "gap": round(e - all_ts[bisect.bisect_right(all_ts, e) - 1], 3)
                             if bisect.bisect_right(all_ts, e) - 1 >= 0 else None})
            stats["n_no_display"] += 1
            continue

        try:
            cands, include_discard = replay_candidates(eng, sess, d)
        except Exception as exc:  # noqa: BLE001
            out_rows.append({"i": i, "t": d.get("t"), "kyoku": kyoku, "kind": kind,
                             "actual": d.get("action"), "status": "replay_error",
                             "error": f"{type(exc).__name__}: {exc}",
                             "frame": row.get("frame"), "gap": round(gap, 3)})
            stats["n_no_candidates"] += 1
            continue
        if not cands:
            out_rows.append({"i": i, "t": d.get("t"), "kyoku": kyoku, "kind": kind,
                             "actual": d.get("action"), "status": "no_candidates",
                             "frame": row.get("frame"), "gap": round(gap, 3)})
            stats["n_no_candidates"] += 1
            continue

        ranked = sorted(cands.items(), key=lambda kv: -kv[1])
        shown = row["action"]
        rank = next((k + 1 for k, (n, _) in enumerate(ranked) if n == shown), None)
        top1_name = ranked[0][0]
        mode = row.get("status")
        stats["n_matched"] += 1
        ms = by_mode.setdefault(mode, {"n": 0, "top1": 0, "top3": 0, "top5": 0})
        ms["n"] += 1
        if rank == 1:
            stats["top1"] += 1
            ms["top1"] += 1
        if rank is not None and rank <= 3:
            stats["top3"] += 1
            ms["top3"] += 1
        if rank is not None and rank <= 5:
            stats["top5"] += 1
            ms["top5"] += 1
        rank_dist[str(rank) if rank is not None else "missing"] = (
            rank_dist.get(str(rank) if rank is not None else "missing", 0) + 1)
        if shown == d.get("action"):
            stats["display_equals_actual"] += 1
        out_rows.append({
            "i": i, "t": d.get("t"), "kyoku": kyoku, "kind": kind,
            "actual": d.get("action"), "status": mode,
            "shown": shown, "shown_q": row.get("q"),
            "frame": row.get("frame"), "gap": round(gap, 3),
            "replay_top": ranked[:5],
            "replay_top1": top1_name,
            "replay_q": cands.get(shown),
            "rank": rank,
            "match_top1": rank == 1,
            "in_top3": rank is not None and rank <= 3,
            "include_discard": include_discard,
        })
    return {"paipu": str(paipu_path), "live": str(live_path), "me": me,
            "raw_dir": raw_dir, "offset": offsets, "stats": stats,
            "by_mode": by_mode, "rank_dist": rank_dist, "rows": out_rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--live-jsonl", required=True)
    ap.add_argument("--me", type=int, default=3)
    ap.add_argument("--raw-dir", default="")
    ap.add_argument("--offset", type=float, default=None)
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = compare(a.paipu, a.live_jsonl, a.me, a.raw_dir or None,
                  a.offset, a.max_gap)
    s = res["stats"]
    n = s["n_matched"]
    print(f"[compare-live] decisions={s['n_decisions']} matched={n} "
          f"no_display={s['n_no_display']} no_cand={s['n_no_candidates']}")
    if n:
        print(f"  shown == replay top1: {s['top1']}/{n} = {s['top1']/n:.1%}")
        print(f"  shown in replay top3: {s['top3']}/{n} = {s['top3']/n:.1%}")
        print(f"  shown in replay top5: {s['top5']}/{n} = {s['top5']/n:.1%}")
    print(f"  shown == human actual: {s['display_equals_actual']}/{n} "
          f"= {s['display_equals_actual']/max(1,n):.1%}")
    for mode, ms in res["by_mode"].items():
        print(f"  [{mode}] n={ms['n']} top1={ms['top1']} top3={ms['top3']} top5={ms['top5']}")
    print("  ranks:", res["rank_dist"])
    print("  offsets:", res["offset"])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[compare-live] written", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
