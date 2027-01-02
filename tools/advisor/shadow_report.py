#!/usr/bin/env python3
"""汇总 live_watch JSONL（onnx / miai / shadow）的聚合统计。

输入是 ``session_start`` / ``live_guard`` / ``live_watch --jsonl`` 产出的
``advice-live-*.jsonl``（可多个文件）。输出只包含计数、比例和延迟分位，
**不包含**单帧建议、手牌、牌河、牌谱、异常消息或 fallback 的详细文本，
因此可以直接贴到汇报/issue 里。需要按牌谱评估 top-k 命中时用
``compare_miai_live.py --paipu ... --me ...``（本工具只读 JSONL 本身）。

线上 JSONL 字段（以 ``live_watch.py`` 当前实现为准）::

    # 决策行（status=advice/call）：完整 payload + engine + miai + timing
    {"ts":..., "status":"advice", "session":..., "frame":..., "frame_ms":...,
     "top":[["1m",0.9]], "special":[], "warnings":[...], ...
     "engine":"shadow",
     "miai":{"available":true, "top1":["1m",0.9], "onnx_top1":["1m",0.9],
             "agree":true, "top":[...5], "special":[...9],
             "legal_calls":[...], "reply":..., "chosen_action":...,
             "confidence":..., "sync_ms":..., "fed":..., "pending":false,
             "advice_ms":..., "fallback":..., "used":"onnx"},
     "timing":{"ocr_ms":..., "lm_ms":..., "miai_sync_ms":...,
               "onnx_ms":..., "miai_adv_ms":..., "total_ms":...}}

    # 非决策行：ts/status/session/frame/frame_ms/extra（+ engine/miai/timing）
    # 非决策行的 miai 是同步块：sync_ms/fed/events/pending/disabled/fallback

    # onnx 模式：没有 engine/miai；timing 可能有（旧日志也可能没有）
    # 引擎初始化失败：engine 仍是 shadow，miai={"available":false,
    #                                            "fallback":"init_failed"}

用法::

    PYTHONPATH=. python3 tools/advisor/shadow_report.py \\
        tools/advisor/data/live/advice-live-20270102.jsonl \\
        [more.jsonl ...] --json /tmp/shadow-report.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

DECISION_STATUSES = ("advice", "call")
# timing 里实际存在的字段（live_watch.py 的 process()）；外加派生 non_ocr_ms。
LAT_KEYS = ("ocr_ms", "lm_ms", "miai_sync_ms", "miai_adv_ms",
            "onnx_ms", "total_ms", "non_ocr_ms")
# 延迟展示顺序
LAT_ORDER = ("ocr_ms", "lm_ms", "miai_sync_ms", "onnx_ms",
             "miai_adv_ms", "total_ms", "non_ocr_ms")
STATUS_ORDER = ("advice", "call", "waiting", "waiting_turn",
                "stabilizing", "riichi", "error", "stopped")


def _pct(vals, p):
    """最近秩分位（与 compare_miai_live.lat_stats / miai_frame_replay 同口径）。"""
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def _num(v):
    """有限数字才返回 float；None/字符串/NaN/Inf 都跳过。"""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def lat_stats(vals):
    """延迟统计；缺失/非法值被跳过（不会填 0）。"""
    clean = [_num(v) for v in vals]
    clean = [v for v in clean if v is not None]
    if not clean:
        return {"n": 0}
    return {
        "n": len(clean),
        "mean": round(sum(clean) / len(clean), 3),
        "p50": round(_pct(clean, 50), 3),
        "p95": round(_pct(clean, 95), 3),
        "p99": round(_pct(clean, 99), 3),
        "max": round(max(clean), 3),
    }


def _rate(a, b):
    return round(float(a) / float(b), 4) if b else None


def _add(d, key, n=1):
    d[key] = d.get(key, 0) + n


def _dict(v):
    return v if isinstance(v, dict) else {}


def _fallback_reason(miai):
    """只保留 fallback 冒号前的分类，丢掉异常消息原文（可能含牌/状态）。"""
    fb = _dict(miai).get("fallback")
    if fb is None or fb == "":
        return None
    head = str(fb).split(":", 1)[0].strip()
    return head or "unknown"


def _top1_name(v):
    """top1 形如 ["1m", 0.9]；也容忍字符串。只用于内部比较，不输出。"""
    if isinstance(v, str):
        return v or None
    if isinstance(v, (list, tuple)) and v:
        name = v[0]
        return str(name) if name is not None and str(name) else None
    return None


def _agree_one(miai):
    """同一条决策行内 MIAI top1 与 ONNX top1 是否一致；缺数据返回 None。"""
    m = _dict(miai)
    if not m.get("available"):
        return None
    a = _top1_name(m.get("top1"))
    b = _top1_name(m.get("onnx_top1"))
    if not a or not b:
        return None
    return a == b


def load_jsonl(path):
    """读取 advice-live JSONL；坏行/空行计数后跳过，不抛出。"""
    rows = []
    stats = {"lines": 0, "valid": 0, "bad": 0, "blank": 0}
    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stats["lines"] += 1
            s = line.strip()
            if not s:
                stats["blank"] += 1
                continue
            try:
                obj = json.loads(s)
            except Exception:  # noqa: BLE001 - 坏行只计数
                stats["bad"] += 1
                continue
            if not isinstance(obj, dict):
                stats["bad"] += 1
                continue
            rows.append(obj)
            stats["valid"] += 1
    return rows, stats


def _actual_name(row):
    """从行内提取实际动作（仅当 JSONL 自带 actual/paipu 字段时）。

    线上 ``live_watch`` JSONL 当前不写这些字段；支持几种常见形状便于未来
    或离线导出的 JSONL 复用：``actual``/``actual_action``/``truth`` 为字符串
    或 {"action": ...}，或 ``paipu`` 对象内含 ``actual``/``action``。
    """
    for key in ("actual", "actual_action", "truth"):
        v = row.get(key)
        if isinstance(v, str) and v:
            return v
        if isinstance(v, dict):
            for k in ("action", "name"):
                a = v.get(k)
                if isinstance(a, str) and a:
                    return a
    p = row.get("paipu")
    if isinstance(p, dict):
        for k in ("actual", "action"):
            a = p.get(k)
            if isinstance(a, str) and a:
                return a
    return None


def _cand_dict(top, special):
    """把 [[name, q], ...] 转成 name->q；非法项跳过，同名取较大 q。"""
    out = {}
    for pair in list(top or []) + list(special or []):
        if not (isinstance(pair, (list, tuple)) and len(pair) >= 2):
            continue
        q = _num(pair[1])
        if q is None:
            continue
        name = str(pair[0]) if pair[0] is not None else ""
        if not name:
            continue
        if name not in out or q > out[name]:
            out[name] = q
    return out


def _rank_of(cands, name):
    if not cands or not name:
        return None
    ranked = sorted(cands.items(), key=lambda kv: (-kv[1], kv[0]))
    for i, (nm, _q) in enumerate(ranked, 1):
        if nm == name:
            return i
    return None


def _empty_actual_engine():
    return {
        "top1": {"hits": 0, "n": 0, "rate": None},
        "top3": {"hits": 0, "n": 0, "rate": None},
        "top5": {"hits": 0, "n": 0, "rate": None},
        "rank_dist": {},
        "has_topk_candidates": False,
    }


def _empty_actual():
    return {
        "status": "skipped",
        "reason": "no actual/paipu fields on decision rows; "
                  "live_watch JSONL does not record paipu truth",
        "rows_with_actual": 0,
        "miai": _empty_actual_engine(),
        "onnx": _empty_actual_engine(),
        "note": ("live JSONL only stores engine top1 for ONNX; top3/top5 for "
                 "ONNX are computed only when onnx_top/onnx_special "
                 "(or onnx.{top,special}) are present"),
    }


def _count_rank(engine, rank, topk=True):
    """按 rank 累计 top1/top3/top5 与 rank_dist。topk=False 只计 top1。"""
    _add(engine["rank_dist"], str(rank) if rank is not None else "missing")
    lim = ("top1", "top3", "top5") if topk else ("top1",)
    for k in lim:
        engine[k]["n"] += 1
        if rank is not None and rank <= int(k[3]):
            engine[k]["hits"] += 1


def _onnx_candidates(row, miai):
    """ONNX 候选：优先显式 onnx_top/onnx_special（全量），否则仅 top1。"""
    top = row.get("onnx_top")
    special = row.get("onnx_special")
    onnx_obj = _dict(row.get("onnx"))
    if top is None and special is None and onnx_obj:
        top = onnx_obj.get("top")
        special = onnx_obj.get("special")
    if isinstance(top, (list, tuple)) or isinstance(special, (list, tuple)):
        return _cand_dict(top, special), True
    one = _top1_name(_dict(miai).get("onnx_top1"))
    if one is None:
        # 旧 onnx 行：top 是 [[name, q], ...] 列表，取第一名。
        top = row.get("top")
        if isinstance(top, (list, tuple)) and top:
            one = _top1_name(top[0])
    if one is None:
        return {}, False
    return {one: 1.0}, False


def summarize_actual(rows):
    """MIAI/ONNX top1/3/5 相对实际动作的命中；没有 actual 字段则跳过。"""
    out = _empty_actual()
    any_actual = False
    miai_eng = out["miai"]
    onnx_eng = out["onnx"]
    for r in rows:
        if r.get("status") not in DECISION_STATUSES:
            continue
        actual = _actual_name(r)
        if not actual:
            continue
        any_actual = True
        out["rows_with_actual"] += 1
        miai = _dict(r.get("miai"))
        # 决策窗口：call 只看特殊动作；advice 看弃牌 + 特殊动作。
        # 可用行内 include_discard 覆盖（离线数据可能写）。
        include_discard = r.get("include_discard")
        if not isinstance(include_discard, bool):
            include_discard = r.get("status") == "advice"
        miai_cands = _cand_dict(miai.get("top") if include_discard else [],
                                miai.get("special"))
        if miai_cands:
            miai_eng["has_topk_candidates"] = True
            _count_rank(miai_eng, _rank_of(miai_cands, actual), topk=True)
        onnx_cands, full = _onnx_candidates(r, miai)
        if onnx_cands:
            if full:
                onnx_eng["has_topk_candidates"] = True
            _count_rank(onnx_eng, _rank_of(onnx_cands, actual), topk=full)
    if not any_actual:
        return out
    out["status"] = "ok"
    out["reason"] = None
    for eng in (miai_eng, onnx_eng):
        for k in ("top1", "top3", "top5"):
            s = eng[k]
            s["rate"] = _rate(s["hits"], s["n"])
    return out


def summarize_rows(rows, files=None, line_stats=None):
    """对已加载的行做聚合（纯内存、不读外部文件）。"""
    line_stats = line_stats or {"lines": len(rows), "valid": len(rows),
                                "bad": 0, "blank": 0}
    by_engine = {}
    for r in rows:
        eng = str(r.get("engine") or "onnx")
        st = str(r.get("status") or "unknown")
        e = by_engine.setdefault(eng, {"total": 0, "by_status": {}})
        e["total"] += 1
        _add(e["by_status"], st)

    decisions = {
        "rows": 0,
        "with_miai_block": 0,
        "miai_available": 0,
        "miai_unavailable": 0,
        "availability_rate": None,
        "agree": 0,
        "diff": 0,
        "agree_considered": 0,
        "agree_rate": None,
        "fallback": 0,
        "fallback_reasons": {},
        "unavailable_reasons": {},
    }
    fallback = {
        "rows_with_fallback": 0,
        "reasons": {},
        "pending_rows": 0,
        "disabled_rows": 0,
        "init_failed_rows": 0,
        "sync_error_rows": 0,
        "miai_error_rows": 0,
        "miai_unavailable_rows": 0,
    }
    errors = {"status_error_rows": 0, "warning_rows": 0, "warnings_total": 0}
    feed = {"rows": 0, "fed_total": 0, "fed_max": 0,
            "events_total": 0, "events_max": 0}
    lat_vals = {k: [] for k in LAT_KEYS}
    timing_rows = 0

    for r in rows:
        st = r.get("status")
        is_dec = st in DECISION_STATUSES
        ms = _dict(r.get("miai"))
        reason = _fallback_reason(ms)

        if is_dec:
            decisions["rows"] += 1
            if isinstance(r.get("miai"), dict):
                decisions["with_miai_block"] += 1
                if ms.get("available"):
                    decisions["miai_available"] += 1
                else:
                    decisions["miai_unavailable"] += 1
                    if reason:
                        _add(decisions["unavailable_reasons"], reason)
                if reason:
                    decisions["fallback"] += 1
                    _add(decisions["fallback_reasons"], reason)
                ag = _agree_one(ms)
                if ag is not None:
                    decisions["agree_considered"] += 1
                    if ag:
                        decisions["agree"] += 1
                    else:
                        decisions["diff"] += 1

        if st == "error":
            errors["status_error_rows"] += 1
        w = r.get("warnings")
        if isinstance(w, (list, tuple)):
            if w:
                errors["warning_rows"] += 1
                errors["warnings_total"] += len(w)
        elif w:
            errors["warning_rows"] += 1
            errors["warnings_total"] += 1

        if reason:
            fallback["rows_with_fallback"] += 1
            _add(fallback["reasons"], reason)
            if reason in ("error", "sync_error"):
                fallback["sync_error_rows"] += 1
            elif reason == "miai_error":
                fallback["miai_error_rows"] += 1
            elif reason == "init_failed":
                fallback["init_failed_rows"] += 1
            elif reason == "miai_unavailable":
                fallback["miai_unavailable_rows"] += 1
        if ms.get("pending"):
            fallback["pending_rows"] += 1
        if ms.get("disabled") or reason == "disabled":
            fallback["disabled_rows"] += 1

        fed = _int(ms.get("fed"))
        if fed is not None:
            feed["rows"] += 1
            feed["fed_total"] += fed
            feed["fed_max"] = max(feed["fed_max"], fed)
        ev = _int(ms.get("events"))
        if ev is not None:
            feed["events_total"] += ev
            feed["events_max"] = max(feed["events_max"], ev)

        t = _dict(r.get("timing"))
        if t:
            timing_rows += 1
        for k in LAT_KEYS:
            if k == "non_ocr_ms":
                continue
            v = _num(t.get(k))
            if v is None:
                if k == "miai_sync_ms":
                    v = _num(ms.get("sync_ms"))
                elif k == "miai_adv_ms":
                    v = _num(ms.get("advice_ms"))
            if v is not None:
                lat_vals[k].append(v)
        ocr = _num(t.get("ocr_ms"))
        total = _num(t.get("total_ms"))
        if ocr is not None and total is not None:
            lat_vals["non_ocr_ms"].append(total - ocr)

    decisions["availability_rate"] = _rate(
        decisions["miai_available"], decisions["with_miai_block"])
    decisions["agree_rate"] = _rate(
        decisions["agree"], decisions["agree_considered"])

    return {
        "files": list(files or []),
        "lines": line_stats,
        "rows_total": len(rows),
        "by_engine": by_engine,
        "decisions": decisions,
        "fallback": fallback,
        "errors": errors,
        "feed": feed,
        "latency": {
            "rows": len(rows),
            "timing_rows": timing_rows,
            "stats": {k: lat_stats(lat_vals[k]) for k in LAT_KEYS},
        },
        "actual": summarize_actual(rows),
    }


def summarize_files(paths):
    """读一个或多个 JSONL 并汇总。文件不可读时抛出 OSError 由调用方处理。"""
    rows = []
    lines = {"lines": 0, "valid": 0, "bad": 0, "blank": 0}
    files = []
    for p in paths:
        r, st = load_jsonl(p)
        rows.extend(r)
        files.append(str(p))
        for k in lines:
            lines[k] += st[k]
    return summarize_rows(rows, files=files, line_stats=lines)


def _fmt_rate(r):
    return "-" if r is None else f"{r * 100:.1f}%"


def render_text(report):
    """人类可读的汇总表（只输出聚合值）。"""
    out = []
    li = report["lines"]
    out.append(f"[shadow-report] files={len(report['files'])} lines={li['lines']} "
               f"valid={li['valid']} bad={li['bad']} blank={li['blank']}")
    engines = report["by_engine"]
    statuses = [s for s in STATUS_ORDER if any(s in e["by_status"]
                                               for e in engines.values())]
    for e in engines.values():
        for s in e["by_status"]:
            if s not in statuses:
                statuses.append(s)
    if engines:
        cols = ["engine", "total", *statuses]
        rows = []
        for eng in sorted(engines):
            e = engines[eng]
            rows.append([eng, str(e["total"]),
                         *[str(e["by_status"].get(s, 0)) for s in statuses]])
        widths = [max(len(cols[i]), *(len(r[i]) for r in rows))
                  for i in range(len(cols))]
        out.append("rows by engine/status:")
        out.append("  " + "  ".join(c.ljust(widths[i]) for i, c in enumerate(cols)))
        for r in rows:
            out.append("  " + "  ".join(r[i].ljust(widths[i])
                                         for i in range(len(cols))))
    else:
        out.append("rows by engine/status: (no valid rows)")

    d = report["decisions"]
    out.append(
        f"MIAI decisions: rows={d['rows']} with_miai_block={d['with_miai_block']} "
        f"available={d['miai_available']} unavailable={d['miai_unavailable']} "
        f"availability={_fmt_rate(d['availability_rate'])}")
    out.append(
        f"fallback decisions: n={d['fallback']} reasons={d['fallback_reasons']}")
    out.append(
        f"ONNX vs MIAI top1 (same decision row): agree={d['agree']} "
        f"diff={d['diff']} considered={d['agree_considered']} "
        f"agree_rate={_fmt_rate(d['agree_rate'])}")
    fb = report["fallback"]
    out.append(
        f"fallback all rows: rows={fb['rows_with_fallback']} "
        f"pending={fb['pending_rows']} disabled={fb['disabled_rows']} "
        f"init_failed={fb['init_failed_rows']} sync_error={fb['sync_error_rows']} "
        f"miai_error={fb['miai_error_rows']} "
        f"miai_unavailable={fb['miai_unavailable_rows']} reasons={fb['reasons']}")
    er = report["errors"]
    out.append(
        f"errors/warnings: status_error_rows={er['status_error_rows']} "
        f"warning_rows={er['warning_rows']} warnings_total={er['warnings_total']}")
    fd = report["feed"]
    out.append(
        f"miai feed: rows={fd['rows']} fed_total={fd['fed_total']} "
        f"fed_max={fd['fed_max']} events_total={fd['events_total']} "
        f"events_max={fd['events_max']}")
    lat = report["latency"]
    out.append(f"latency ms (all rows with timing; timing_rows="
               f"{lat['timing_rows']}/{lat['rows']}):")
    out.append("  " + "  ".join(f"{h:<12}" for h in
                                ("field", "n", "p50", "p95", "max")))
    for k in LAT_ORDER:
        s = lat["stats"].get(k) or {"n": 0}
        if not s.get("n"):
            continue
        out.append("  " + "  ".join([
            f"{k:<12}", f"{s['n']:<12}",
            f"{s.get('p50', '-'):<12}", f"{s.get('p95', '-'):<12}",
            f"{s.get('max', '-'):<12}",
        ]))
    if not any((lat["stats"].get(k) or {}).get("n") for k in LAT_ORDER):
        out.append("  (no timing fields; old JSONL)")
    act = report["actual"]
    if act["status"] == "skipped":
        out.append(f"actual top-k: skipped ({act['reason']})")
    else:
        out.append(f"actual top-k: rows_with_actual={act['rows_with_actual']}")
        for tag in ("miai", "onnx"):
            eng = act[tag]
            bits = []
            for k in ("top1", "top3", "top5"):
                s = eng[k]
                if s["n"]:
                    bits.append(f"{k}={s['hits']}/{s['n']}({_fmt_rate(s['rate'])})")
                else:
                    bits.append(f"{k}=n/a")
            out.append(f"  {tag:4s} " + " ".join(bits)
                       + f" ranks={eng['rank_dist']}")
        if not act["onnx"]["has_topk_candidates"]:
            out.append("  note: ONNX top3/top5 need onnx_top/onnx_special fields; "
                       "only top1 is available in live shadow rows")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="汇总 live_watch advice-live JSONL（不输出原始决策/牌谱）")
    ap.add_argument("jsonl", nargs="+",
                    help="一个或多个 advice-live-*.jsonl（按行统计；不要重复传同一文件）")
    ap.add_argument("--json", default="", help="JSON 摘要输出路径（可选）")
    a = ap.parse_args(argv)
    try:
        report = summarize_files(a.jsonl)
    except OSError as exc:
        print(f"[shadow-report] cannot read input: {exc}", file=sys.stderr)
        return 2
    print(render_text(report))
    if a.json:
        try:
            out = Path(a.json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                           encoding="utf-8")
        except OSError as exc:
            print(f"[shadow-report] cannot write {a.json}: {exc}", file=sys.stderr)
            return 2
        print(f"written {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
