#!/usr/bin/env python3
"""线上 shadow JSONL 评估：MIAI 可用率 / 命中 / 延迟 / 错误。

输入 ``live_watch --engine shadow --jsonl ...`` 产出的 ``advice-live-*.jsonl``
（每行带 ``engine`` 与 ``miai`` 块）以及对应牌谱，输出：

- shadow 决策帧数（status=advice/call）与 MIAI available / fallback / unavailable；
- MIAI 与 ONNX 的 top1 一致率（行级 ``miai.agree`` 与对齐后的 engine_compare）；
- MIAI/ONNX 对实际牌谱的 top1/top3/top5（strict + lenient，口径与
  ``compare_miai_replay`` 完全一致，直接调用其 ``analyze``）；
- 决策帧延迟 p50/p95（ocr_ms、miai_sync_ms、非 OCR 额外、ONNX、miai advice）；
- sync error / disabled / unexpected 分类计数；
- 可按局（重复 --paipu/--me/--session）与按 kyoku 统计。

用法::

  PYTHONPATH=. python3 tools/advisor/compare_miai_live.py \
    --live-jsonl /path/advice-live-20270101.jsonl \
    --paipu /path/270101-25cad582-....json --me 3 \
    [--session ms-2027-01-01-1503] [--out result.json]

线上 JSONL 与离线 ``miai_frame_replay`` JSONL 的差异
----------------------------------------------------
- ``live_watch --jsonl`` 现在决策行（advice/call）与非决策行都会写
  ``timing``：``ocr_ms``（Image.open+norm_image+Tracker.update）、``lm_ms``
  （live_model.sync）、``miai_sync_ms``、``onnx_ms``（suggest_obs）、
  ``miai_adv_ms`` 与 ``total_ms``（process 开始到 live_advice.json 写回）；
  无对应阶段时省略该键。本脚本优先读 ``row["timing"]``，并计算
  ``non_ocr_ms = total_ms - ocr_ms``。旧 JSONL 没有 timing 时回退到
  ``miai`` 块的 ``sync_ms`` / ``advice_ms``；其余字段输出 ``{"n": 0}``，
  不会把 0 当成真实延迟。
- ``status=error`` 是旧 ONNX/LiveModel 管线的错误帧（例如 model not
  synchronized），不是 MIAI fallback；分别计入 ``status_errors``。
- fallback 以 ``sync_error:`` / ``miai_error:`` 开头的异常文本在旧 JSONL 中
  只保留前段；分类按冒号前的 reason 做。

对齐/打分复用 ``compare_miai_replay.analyze(..., rows=...)``（本分支给该函数
增加了 rows 参数），偏移估计复用 ``compare_live.estimate_live_offset``，
MIAI/ONNX 候选与 top-k 排序不在此处重复实现。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.advisor import compare_live, compare_miai_replay, paipu

SELF_KINDS = compare_live.SELF_KINDS
CALL_KINDS = compare_live.CALL_KINDS
DECISION_STATUSES = ("advice", "call")
LAT_KEYS = ("ocr_ms", "lm_ms", "miai_sync_ms", "onnx_ms", "miai_adv_ms", "total_ms")
# compare_miai_replay 与旧版 analyze 的口径：strict=字面牌名，lenient=加动作中文标签
_KNOWN_FALLBACKS = (None, "miai_unavailable", "disabled", "error", "sync_error",
                    "miai_error", "init_failed")


def _pct(vals, p):
    """与 ``miai_frame_replay.pct`` 相同的最近秩分位（保留以便口径一致）。"""
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def lat_stats(vals):
    """与 ``miai_frame_replay.lat_stats`` 相同的输出形状。"""
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "p50": round(_pct(vals, 50), 3),
        "p95": round(_pct(vals, 95), 3),
        "p99": round(_pct(vals, 99), 3),
        "max": round(max(vals), 3),
    }


def _rate(a, b):
    return round(float(a) / float(b), 4) if b else None


def select_rows(rows, session=None, t_min=None, t_max=None):
    """按 session 与 frame_ts 时间窗过滤（时间窗用于同一 JSONL 多局隔离）。"""
    out = []
    for r in rows:
        raw = r.get("raw") or {}
        if session is not None and raw.get("session") != session:
            continue
        ts = r.get("frame_ts")
        if t_min is not None and ts < t_min:
            continue
        if t_max is not None and ts > t_max:
            continue
        out.append(r)
    return out


def latency_from_rows(rows):
    """决策帧（advice/call）延迟统计；缺失的 timing 字段不会被填 0。

    timing 存在时直接用 timing 的字段；没有 timing 时仅从 ``miai`` 块回退
    ``miai_sync_ms`` / ``miai_adv_ms``（线上 JSONL 可得的两个）。非 OCR 额外 =
    total_ms - ocr_ms（仅当两者都有时）。
    """
    dec = [r for r in rows if r.get("status") in DECISION_STATUSES]
    vals = {k: [] for k in LAT_KEYS}
    vals["non_ocr_ms"] = []
    timing_rows = 0
    for r in dec:
        raw = r.get("raw") or {}
        t = raw.get("timing") or {}
        ms = raw.get("miai") or {}
        if t:
            timing_rows += 1
        for k in LAT_KEYS:
            v = t.get(k)
            if v is None:
                if k == "miai_sync_ms":
                    v = ms.get("sync_ms")
                elif k == "miai_adv_ms":
                    v = ms.get("advice_ms")
            if v is not None:
                vals[k].append(float(v))
        if t.get("total_ms") is not None and t.get("ocr_ms") is not None:
            vals["non_ocr_ms"].append(float(t["total_ms"]) - float(t["ocr_ms"]))
    out = {k: lat_stats(v) for k, v in vals.items()}
    out["decision_rows"] = len(dec)
    out["timing_rows"] = timing_rows
    return out


def classify_errors(rows):
    """sync error / disabled / unexpected 等分类（按所有 shadow 行统计）。"""
    out = {
        "sync_errors": 0,
        "disabled": 0,
        "unexpected": 0,
        "init_failed": 0,
        "status_errors": 0,
        "miai_advice_errors": 0,
        "other_fallback": 0,
        "pending_rows": 0,
        "fallback_reasons": {},
    }
    reasons = {}
    for r in rows:
        raw = r.get("raw") or {}
        ms = raw.get("miai") or {}
        fb = ms.get("fallback")
        reason = None if fb is None else str(fb).split(":", 1)[0]
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        is_sync = reason in ("error", "sync_error")
        is_disabled = bool(ms.get("disabled")) or reason == "disabled"
        is_advice_error = reason == "miai_error"
        is_init_failed = reason == "init_failed"
        is_other = reason is not None and reason not in _KNOWN_FALLBACKS
        is_status_error = raw.get("status") == "error"
        if is_sync:
            out["sync_errors"] += 1
        if is_disabled:
            out["disabled"] += 1
        if is_advice_error:
            out["miai_advice_errors"] += 1
        if is_init_failed:
            out["init_failed"] += 1
        if is_status_error:
            out["status_errors"] += 1
        if is_other:
            out["other_fallback"] += 1
        if is_advice_error or is_status_error or is_other:
            out["unexpected"] += 1
        if ms.get("pending"):
            out["pending_rows"] += 1
    out["fallback_reasons"] = reasons
    return out


def by_kyoku(details):
    """按 kyoku 汇总已对齐决策的 lenient 命中（details 来自 analyze）。"""
    out = {}
    for it in details or []:
        if "miai_rank" not in it:
            continue
        key = str(it.get("kyoku"))
        st = out.setdefault(key, {
            "matched": 0,
            "miai_lenient_top1": 0, "miai_lenient_top3": 0, "miai_lenient_top5": 0,
            "onnx_lenient_top1": 0, "onnx_lenient_top3": 0, "onnx_lenient_top5": 0,
        })
        st["matched"] += 1
        for tag, prefix in (("miai", "miai_rank"), ("onnx", "onnx_rank")):
            rk = it.get(prefix)
            if rk == 1:
                st[f"{tag}_lenient_top1"] += 1
            if rk is not None and rk <= 3:
                st[f"{tag}_lenient_top3"] += 1
            if rk is not None and rk <= 5:
                st[f"{tag}_lenient_top5"] += 1
    return out


def _compute_rates(obj):
    rows = obj.get("rows") or {}
    n = rows.get("n_decision_rows") or 0
    agree = rows.get("agree") or 0
    diff = rows.get("diff") or 0
    out = {
        "miai_available_rate": _rate(rows.get("miai_available") or 0, n),
        "miai_onnx_top1_agree_rate": _rate(agree, agree + diff),
    }
    matched = obj.get("n_matched") or 0
    for tag in ("miai", "onnx"):
        for label in ("strict", "lenient"):
            s = (obj.get(tag) or {}).get(label) or {}
            for k in ("top1", "top3", "top5"):
                out[f"{tag}_{label}_{k}_rate"] = _rate(s.get(k) or 0, matched)
    return out


def evaluate_game(live_path, rows, paipu_path, me, session=None, raw_dir=None,
                  offset=None, max_gap=2.0, margin=60.0):
    """评估单局：返回 (结果 dict, 本局过滤后的 rows)。

    时间窗 = 牌谱决策 abs_t 的 [min-margin, max+margin]；用于同一 JSONL 里
    多局时只统计本局的行。margin=0 关闭时间窗过滤。
    """
    doc = paipu.load(str(paipu_path), me, None).result()
    decisions = doc.get("decisions") or []
    dts = [float(d["abs_t"]) for d in decisions
           if d.get("abs_t") and d.get("kind") in (SELF_KINDS | CALL_KINDS)]
    t_min = min(dts) - margin if dts and margin and margin > 0 else None
    t_max = max(dts) + margin if dts and margin and margin > 0 else None
    game_rows = select_rows(rows, session=session, t_min=t_min, t_max=t_max)
    res = compare_miai_replay.analyze(
        str(paipu_path), me, str(live_path), raw_dir=raw_dir, offset=offset,
        max_gap=max_gap, summary_path=None, rows=game_rows)
    game = dict(res)
    game.update({
        "session": session,
        "frames_total": len(game_rows),
        "window": [t_min, t_max],
        "latency_decision_frames": latency_from_rows(game_rows),
        "error_counts": classify_errors(game_rows),
        "by_kyoku": by_kyoku(res.get("details")),
    })
    game["rates"] = _compute_rates(game)
    return game, game_rows


def _merge_reason_dict(dst, src):
    for k, v in (src or {}).items():
        dst[k] = dst.get(k, 0) + v


def pool_games(games, pooled_rows):
    def blank_engine():
        return {"strict": {"top1": 0, "top3": 0, "top5": 0, "rank_dist": {}},
                "lenient": {"top1": 0, "top3": 0, "top5": 0, "rank_dist": {}}}

    pooled = {
        "n_games": len(games),
        "frames_total": sum(g.get("frames_total") or 0 for g in games),
        "rows": {"n_decision_rows": 0, "miai_available": 0, "miai_unavailable": 0,
                 "miai_fallback": 0, "agree": 0, "diff": 0, "by_status": {},
                 "fallback_reasons": {}},
        "n_decisions": 0, "n_matched": 0, "n_no_display": 0, "n_no_miai": 0,
        "n_no_candidates": 0, "engine_same_top1": 0, "engine_diff_top1": 0,
        "miai": blank_engine(), "onnx": blank_engine(),
        "engine_compare": {"n": 0, "miai_equals_onnx_top1": 0},
        "error_counts": {
            "sync_errors": 0, "disabled": 0, "unexpected": 0, "init_failed": 0,
            "status_errors": 0, "miai_advice_errors": 0, "other_fallback": 0,
            "pending_rows": 0, "fallback_reasons": {},
        },
        "latency_decision_frames": latency_from_rows(pooled_rows),
    }
    for g in games:
        for k in ("n_decisions", "n_matched", "n_no_display", "n_no_miai",
                  "n_no_candidates", "engine_same_top1", "engine_diff_top1"):
            pooled[k] += g.get(k) or 0
        r = g.get("rows") or {}
        for k in ("n_decision_rows", "miai_available", "miai_unavailable",
                  "miai_fallback", "agree", "diff"):
            pooled["rows"][k] += r.get(k) or 0
        _merge_reason_dict(pooled["rows"]["fallback_reasons"], r.get("fallback_reasons"))
        for status, st in (r.get("by_status") or {}).items():
            dst = pooled["rows"]["by_status"].setdefault(
                status, {"n": 0, "available": 0, "agree": 0, "diff": 0})
            for k in ("n", "available", "agree", "diff"):
                dst[k] += st.get(k) or 0
        for tag in ("miai", "onnx"):
            for label in ("strict", "lenient"):
                src = ((g.get(tag) or {}).get(label) or {})
                dst = pooled[tag][label]
                for k in ("top1", "top3", "top5"):
                    dst[k] += src.get(k) or 0
                for rk, c in (src.get("rank_dist") or {}).items():
                    dst["rank_dist"][rk] = dst["rank_dist"].get(rk, 0) + c
        for k in ("n", "miai_equals_onnx_top1"):
            pooled["engine_compare"][k] += (g.get("engine_compare") or {}).get(k) or 0
        ec = g.get("error_counts") or {}
        for k, v in ec.items():
            if k == "fallback_reasons":
                _merge_reason_dict(pooled["error_counts"]["fallback_reasons"], v)
            elif isinstance(v, (int, float)):
                pooled["error_counts"][k] += v
    pooled["rates"] = _compute_rates(pooled)
    return pooled


def _print_game(label, g, pooled=False):
    r = g.get("rows") or {}
    n = r.get("n_decision_rows") or 0
    print(f"[{label}] frames={g.get('frames_total')} decision_frames={n} "
          f"offset={g.get('offset')} session={g.get('session')}")
    print(f"  MIAI available={r.get('miai_available', 0)}/{n} "
          f"unavailable={r.get('miai_unavailable', 0)} "
          f"fallback={r.get('miai_fallback', 0)} reasons={r.get('fallback_reasons')}")
    agree, diff = r.get("agree", 0), r.get("diff", 0)
    rate = (agree / (agree + diff)) if (agree + diff) else 0.0
    print(f"  MIAI vs ONNX top1 agree={agree} diff={diff} ({rate:.1%})")
    print(f"  aligned: decisions={g.get('n_decisions')} matched={g.get('n_matched')} "
          f"no_display={g.get('n_no_display')} no_miai={g.get('n_no_miai')} "
          f"no_candidates={g.get('n_no_candidates')}")
    m = max(1, g.get("n_matched") or 0)
    for tag in ("miai", "onnx"):
        for lab in ("lenient", "strict"):
            s = (g.get(tag) or {}).get(lab) or {}
            print(f"  {tag:4s} {lab:7s} top1={s.get('top1', 0)}/{m} "
                  f"({(s.get('top1', 0) / m):.1%}) top3={s.get('top3', 0)} "
                  f"({(s.get('top3', 0) / m):.1%}) top5={s.get('top5', 0)} "
                  f"({(s.get('top5', 0) / m):.1%})")
    ec = g.get("engine_compare") or {}
    print(f"  engine top1 compare: n={ec.get('n')} same={ec.get('miai_equals_onnx_top1')}")
    err = g.get("error_counts") or {}
    print("  errors: " + ", ".join(f"{k}={v}" for k, v in err.items()
                                   if k != "fallback_reasons"))
    if err.get("fallback_reasons"):
        print(f"    fallback_reasons={err['fallback_reasons']}")
    lat = g.get("latency_decision_frames") or {}
    pads = []
    for k in ("ocr_ms", "miai_sync_ms", "non_ocr_ms", "onnx_ms", "miai_adv_ms", "total_ms"):
        s = lat.get(k) or {}
        pads.append(f"{k}=p50 {s.get('p50', '-')}/p95 {s.get('p95', '-')} (n={s.get('n', 0)})")
    print("  latency: " + "; ".join(pads))
    print(f"    timing_rows={lat.get('timing_rows', 0)}/{lat.get('decision_rows', 0)}")
    if not pooled and g.get("by_kyoku"):
        print("  by_kyoku (lenient):")
        for k, v in g["by_kyoku"].items():
            print(f"    {k}: matched={v['matched']} MIAI {v['miai_lenient_top1']}/"
                  f"{v['miai_lenient_top3']}/{v['miai_lenient_top5']} "
                  f"ONNX {v['onnx_lenient_top1']}/{v['onnx_lenient_top3']}/{v['onnx_lenient_top5']}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="评估 live_watch shadow JSONL（MIAI 可用率/命中/延迟/错误）")
    ap.add_argument("--live-jsonl", required=True,
                    help="live_watch --engine shadow --jsonl 产出的 advice-live-*.jsonl")
    ap.add_argument("--paipu", required=True, action="append",
                    help="对应牌谱 JSON（可重复，多局时与 --me 一一对应）")
    ap.add_argument("--me", type=int, required=True, action="append",
                    help="自己的 seat（可重复，与 --paipu 一一对应）")
    ap.add_argument("--session", action="append", default=None,
                    help="可选：只统计该 session；多局时可重复一一对应")
    ap.add_argument("--raw-dir", default=None,
                    help="可选：录制帧目录（透传，当前对齐不使用）")
    ap.add_argument("--offset", type=float, default=None,
                    help="可选：显式帧/牌谱偏移（默认用 compare_live 估计）")
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=60.0,
                    help="按牌谱决策时间隔离同一 JSONL 多局的时间窗余量秒数；0 关闭")
    ap.add_argument("--out", default="", help="结果 JSON 输出路径（可选）")
    a = ap.parse_args(argv)

    if len(a.paipu) != len(a.me):
        ap.error("--paipu 与 --me 数量必须一致")
    if a.session:
        if len(a.session) == 1:
            sessions = list(a.session) * len(a.paipu)
        elif len(a.session) == len(a.paipu):
            sessions = list(a.session)
        else:
            ap.error("--session 必须 1 个或与 --paipu 数量一致")
    else:
        sessions = [None] * len(a.paipu)

    live_path = Path(a.live_jsonl)
    rows = compare_miai_replay.load_rows(live_path)
    if not rows:
        print(f"[compare-miai-live] no valid rows in {live_path}", file=sys.stderr)
        return 2
    games, pooled_rows = [], []
    for paipu_path, me, sess in zip(a.paipu, a.me, sessions):
        game, game_rows = evaluate_game(
            str(live_path), rows, paipu_path, me, session=sess, raw_dir=a.raw_dir,
            offset=a.offset, max_gap=a.max_gap, margin=a.margin)
        games.append(game)
        pooled_rows.extend(game_rows)
    pooled = pool_games(games, pooled_rows)
    out = {"live_jsonl": str(live_path), "games": games, "pooled": pooled}
    print(f"[compare-miai-live] live={live_path} games={len(games)}")
    for i, g in enumerate(games):
        _print_game(f"game{i + 1}", g)
    if len(games) > 1:
        _print_game("pooled", pooled, pooled=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print("written", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
