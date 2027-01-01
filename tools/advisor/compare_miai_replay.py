#!/usr/bin/env python3
"""离线/实时 shadow 结果分析：MIAI vs ONNX vs 实际牌谱。

输入是 ``miai_frame_replay.py`` 的逐帧 JSONL（或 live_watch ``--engine shadow``
写出的 JSONL），以及对应牌谱。对齐口径复用 ``compare_live.py``：按牌谱决策
abs_t 与会话帧时间估偏移，取决策前最近一条匹配状态（advice/call）的记录。

MIAI 候选来自 shadow 日志里的 ``miai.top`` + ``miai.special``（已映射到
46 维 advice 命名），ONNX 候选来自 ``advice.compute(paipu, me, top=5)``（与
compare_live 的完整 top5 回放一致）。输出 top1/top3/top5、引擎差异率、MIAI
不可用/fallback/unmatched 计数，以及重放 summary 里的延迟统计。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.advisor import advice, compare_live

SELF_KINDS = compare_live.SELF_KINDS
CALL_KINDS = compare_live.CALL_KINDS
SPECIAL_LABEL = {"pon": "碰", "chi": "吃", "daiminkan": "杠", "ankan": "杠",
                 "kakan": "杠", "ron": "和了", "tsumo": "和了", "riichi": "立直"}


def _action(row: dict):
    status = row.get("status")
    if status == "advice":
        top = row.get("top") or []
        if top:
            return top[0][0]
    elif status == "call":
        sp = row.get("special") or []
        if sp:
            return sp[0][0]
    return None


def load_rows(path):
    rows, seen = [], set()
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
            rows.append({
                "frame_ms": int(ms), "frame_ts": float(ms) / 1000.0,
                "frame": r.get("frame"), "status": r.get("status"),
                "action": _action(r), "top": r.get("top") or [],
                "special": r.get("special") or [],
                "miai": r.get("miai"), "raw": r,
            })
    rows.sort(key=lambda x: x["frame_ts"])
    return rows


def _cands_from_top_special(top, special):
    d: dict[str, float] = {}
    for name, q in top or []:
        d[str(name)] = float(q)
    for name, q in special or []:
        d[str(name)] = max(d.get(str(name), float("-inf")), float(q))
    return d


def _cands_onnx(adv_out, i, d):
    cands, include = compare_live.replay_candidates(adv_out, i, d)
    return cands, include


def _miai_cands(ms: dict, include_discard: bool) -> dict[str, float]:
    """MIAI shadow 候选：鸣牌窗口只看特殊动作（过/吃/碰/杠/和了）。

    shadow 块里的 ``top`` 始终是引擎的弃牌分布；对吃碰杠/和了决策若把它混进来，
    会把真正要比较的特殊动作压到很低的 rank，造成假性低命中。
    """
    return _cands_from_top_special(
        ms.get("top") if include_discard else [], ms.get("special"))


def _rank(cands: dict, accepted: set[str]):
    if not cands:
        return None, None
    ranked = sorted(cands.items(), key=lambda kv: -kv[1])
    for k, (name, _q) in enumerate(ranked):
        if name in accepted:
            return k + 1, ranked[0][0]
    return None, ranked[0][0]


def _accepted(d: dict, lenient: bool) -> set[str]:
    names = {str(d.get("action"))} if d.get("action") is not None else set()
    if lenient:
        label = SPECIAL_LABEL.get(str(d.get("kind")))
        if label:
            names.add(label)
    return names


def analyze(paipu_path, me, replay_path, raw_dir=None, offset=None, max_gap=2.0,
            summary_path=None, rows=None):
    """analyze 对齐口径。

    ``rows`` 可选：调用方已用 ``load_rows`` 载入并过滤/排序好时可直接传入
    （live 评估按 session/时间窗过滤用）；不传时从 ``replay_path`` 读取。
    """
    doc = __import__("tools.advisor.paipu", fromlist=["load"]).load(
        paipu_path, me, None).result()
    decisions = doc.get("decisions") or []
    if rows is None:
        rows = load_rows(replay_path)
    else:
        rows = sorted(rows, key=lambda x: x["frame_ts"])
    if offset is None:
        offset = compare_live.estimate_live_offset(decisions, rows, max_gap)
    all_ts = [r["frame_ts"] for r in rows]
    adv_out = advice.compute(str(paipu_path), me, top=5)

    # 1) frame-level decision rows: MIAI availability / fallback / ONNX diff rate
    row_stats = {"n_decision_rows": 0, "miai_available": 0, "miai_unavailable": 0,
                 "miai_fallback": 0, "agree": 0, "diff": 0, "by_status": {}}
    fallback_reasons = {}
    for r in rows:
        if r["status"] not in ("advice", "call"):
            continue
        row_stats["n_decision_rows"] += 1
        ms = r["miai"] or {}
        st = row_stats["by_status"].setdefault(
            r["status"], {"n": 0, "available": 0, "agree": 0, "diff": 0})
        st["n"] += 1
        if ms.get("fallback"):
            row_stats["miai_fallback"] += 1
            key = str(ms.get("fallback")).split(":", 1)[0]
            fallback_reasons[key] = fallback_reasons.get(key, 0) + 1
        if ms.get("available"):
            row_stats["miai_available"] += 1
            st["available"] += 1
            mt = ms.get("top1")
            ot = ms.get("onnx_top1")
            if mt and ot:
                if mt[0] == ot[0]:
                    row_stats["agree"] += 1
                    st["agree"] += 1
                else:
                    row_stats["diff"] += 1
                    st["diff"] += 1
        else:
            row_stats["miai_unavailable"] += 1
    row_stats["fallback_reasons"] = fallback_reasons

    # 2) aligned with paipu decisions
    res = {
        "paipu": str(paipu_path), "me": me, "replay": str(replay_path),
        "offset": float(offset), "max_gap": max_gap, "rows": row_stats,
        "n_decisions": 0, "n_matched": 0, "n_no_display": 0, "n_no_miai": 0,
        "n_no_candidates": 0, "engine_same_top1": 0, "engine_diff_top1": 0,
        "miai": {"strict": {"top1": 0, "top3": 0, "top5": 0, "rank_dist": {}},
                 "lenient": {"top1": 0, "top3": 0, "top5": 0, "rank_dist": {}}},
        "onnx": {"strict": {"top1": 0, "top3": 0, "top5": 0, "rank_dist": {}},
                 "lenient": {"top1": 0, "top3": 0, "top5": 0, "rank_dist": {}}},
        "engine_compare": {"n": 0, "miai_equals_onnx_top1": 0},
        "details": [],
    }
    for i, d in enumerate(decisions):
        kind = d.get("kind")
        if kind not in SELF_KINDS | CALL_KINDS or not d.get("abs_t"):
            continue
        res["n_decisions"] += 1
        e = float(d["abs_t"]) + float(offset)
        expect = "call" if kind in CALL_KINDS else "advice"
        j = __import__("bisect").bisect_right(all_ts, e) - 1
        row = None
        gap = None
        while j >= 0:
            r = rows[j]
            g = e - r["frame_ts"]
            if g > max_gap:
                break
            if r["status"] == expect and r["action"]:
                row, gap = r, g
                break
            j -= 1
        if row is None:
            res["n_no_display"] += 1
            res["details"].append({"i": i, "t": d.get("t"), "kind": kind,
                                   "actual": d.get("action"), "status": "no_display"})
            continue
        ms = row["miai"] or {}
        if not ms.get("available"):
            res["n_no_miai"] += 1
            res["details"].append({
                "i": i, "t": d.get("t"), "kind": kind, "actual": d.get("action"),
                "status": "no_miai", "fallback": ms.get("fallback"),
                "frame": row["frame"], "gap": round(gap, 3)})
            continue
        onnx_cands, include_discard = _cands_onnx(adv_out, i, d)
        miai_cands = _miai_cands(ms, include_discard)
        res["n_matched"] += 1
        if not miai_cands and not onnx_cands:
            res["n_no_candidates"] += 1
        item = {"i": i, "t": d.get("t"), "kyoku": d.get("kyoku"), "kind": kind,
                "actual": d.get("action"), "expect": expect,
                "frame": row["frame"], "gap": round(gap, 3),
                "include_discard": include_discard,
                "miai_fallback": ms.get("fallback")}
        for label, lenient in (("strict", False), ("lenient", True)):
            acc = _accepted(d, lenient)
            rk_m, top_m = _rank(miai_cands, acc)
            rk_o, top_o = _rank(onnx_cands, acc if lenient else {str(d.get("action"))})
            # ONNX 与 compare_live 同口径：严格字面匹配也用字面 accepted；lenient 用同一 accepted
            for tag, rk in (("miai", rk_m), ("onnx", rk_o)):
                dst = res[tag][label]
                dst["rank_dist"][str(rk) if rk is not None else "missing"] = (
                    dst["rank_dist"].get(str(rk) if rk is not None else "missing", 0) + 1)
                if rk == 1:
                    dst["top1"] += 1
                if rk is not None and rk <= 3:
                    dst["top3"] += 1
                if rk is not None and rk <= 5:
                    dst["top5"] += 1
            if label == "lenient":
                item.update({"miai_rank": rk_m, "onnx_rank": rk_o,
                             "miai_top1": top_m, "onnx_top1": top_o,
                             "miai_cands": sorted(miai_cands.items(),
                                                  key=lambda kv: -kv[1])[:5],
                             "onnx_cands": sorted(onnx_cands.items(),
                                                  key=lambda kv: -kv[1])[:5]})
                # engine top1 comparison (max q over each engine's legal candidates)
                res["engine_compare"]["n"] += 1
                if top_m == top_o:
                    res["engine_compare"]["miai_equals_onnx_top1"] += 1
                if rk_m is not None and rk_m <= 5:
                    pass
        res["details"].append(item)
    if summary_path and Path(summary_path).exists():
        res["summary"] = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--me", type=int, required=True)
    ap.add_argument("--replay-jsonl", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--offset", type=float, default=None)
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = analyze(a.paipu, a.me, a.replay_jsonl, offset=a.offset,
                  max_gap=a.max_gap, summary_path=a.summary or None)
    print(f"[compare-miai] decisions={res['n_decisions']} matched={res['n_matched']} "
          f"no_display={res['n_no_display']} no_miai={res['n_no_miai']} "
          f"no_candidates={res['n_no_candidates']} offset={res['offset']}")
    for tag in ("miai", "onnx"):
        for label in ("strict", "lenient"):
            s = res[tag][label]
            n = max(1, res["n_matched"])
            print(f"  {tag:4s} {label:7s} top1={s['top1']}/{n}={s['top1']/n:.1%} "
                  f"top3={s['top3']}/{n}={s['top3']/n:.1%} "
                  f"top5={s['top5']}/{n}={s['top5']/n:.1%} ranks={s['rank_dist']}")
    print("  engine top1 (lenient candidates):",
          res["engine_compare"])
    print("  rows:", {k: v for k, v in res["rows"].items() if k != "by_status"})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print("written", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
