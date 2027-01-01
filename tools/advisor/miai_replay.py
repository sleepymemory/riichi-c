#!/usr/bin/env python3
"""MIAI 离线重放验证：用真实牌谱事件驱动 LiveModel + MiaiEngine。

重放口径：
* 逐条 mjai 事件更新 LiveModel（与实时一样按 Tracker 可见状态同步），
  在自家每个决策动作前调用 MiaiEngine.advice(mask) 取 top-5 / 特殊动作。
* 用 compare_live 的同一套时间偏移/行匹配逻辑，把牌谱决策对齐到
  advice JSONL（旧 ONNX 路径实际显示的动作），计算两引擎差异率。
* 实际动作的候选排名口径同 compare_live（候选=弃牌 top + special，
  按 q 排序；实际动作名：dahai/riichi 用牌名，鸣牌用 吃/碰/杠/和了）。

用法：
  python3 -m tools.advisor.miai_replay \
      --paipu tools/advisor/data/paipu/xxx.json --me 0 \
      --live-jsonl tools/advisor/data/live/advice-live-20270101.jsonl \
      --out /tmp/miai_replay_g1.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.advisor import bridge, compare_live, paipu
from tools.advisor.live_model import LiveModel
from tools.advisor.live_watch import pick_one_action
from tools.advisor.miai_engine import MiaiEngine

CALL_KINDS = {"chi", "pon", "daiminkan", "ron"}
SELF_KINDS = {"dahai", "riichi", "ankan", "kakan", "tsumo"}
# 牌谱决策 kind → 建议里显示的动作名（鸣牌/和了/杠是聚合名）
CALL_ACTION_NAME = {
    "chi": "吃", "pon": "碰", "daiminkan": "杠", "ankan": "杠", "kakan": "杠",
    "ron": "和了", "tsumo": "和了",
}
DECISION_EVENT_KINDS = {"dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "hora"}


def base(tile):
    return {"5mr": "5m", "5pr": "5p", "5sr": "5s"}.get(tile, tile)


def remove_tile(hand, tile):
    for i, t in enumerate(hand):
        if t == tile:
            hand.pop(i)
            return
    for i, t in enumerate(hand):
        if base(t) == base(tile):
            hand.pop(i)
            return


class TrackerLike:
    """牌谱事件 → LiveModel 实际会看到的 Tracker 状态（与 tests 里同源）。"""

    def __init__(self, me):
        self.me = me
        self.hands = [[] for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.rivers = [[] for _ in range(4)]
        self.scores = [25000] * 4
        self.riichi = [False] * 4
        self.dora = []
        self.oya = 0
        self.bakaze = "E"
        self.kyoku = 1
        self.honba = 0
        self.kyotaku = 0
        self.last_discard = None
        self.last_seat = None
        self.last_tsumo = None
        self.hand_drawn = None

    def rel(self, p):
        return (p - self.me) % 4

    def state(self):
        me = self.me
        return {
            "bakaze": self.bakaze,
            "jikaze": "ESWN"[(me - self.oya) % 4],
            "kyoku": self.kyoku,
            "honba": self.honba,
            "kyotaku": self.kyotaku,
            "scores": [self.scores[(me + i) % 4] for i in range(4)],
            "hand": list(self.hands[me]),
            "melds": [[dict(x) for x in self.melds[(me + i) % 4]] for i in range(4)],
            "rivers": [list(self.rivers[(me + i) % 4]) for i in range(4)],
            "dora": list(self.dora),
            "riichi": [self.riichi[(me + i) % 4] for i in range(4)],
            "riichi_accepted": [self.riichi[(me + i) % 4] for i in range(4)],
            "last_discard": self.last_discard,
            "last_discard_seat": None if self.last_seat is None else self.rel(self.last_seat),
            "last_tsumo": self.last_tsumo,
            "hand_drawn": self.hand_drawn,
        }

    def update(self, ev):
        t = ev.get("type")
        a = ev.get("actor")
        me = self.me
        if t == "start_kyoku":
            self.hands = [list(h) for h in ev["tehais"]]
            self.melds = [[] for _ in range(4)]
            self.rivers = [[] for _ in range(4)]
            self.scores = list(ev["scores"])
            self.riichi = [False] * 4
            self.dora = [ev["dora_marker"]]
            self.oya = int(ev["oya"])
            self.bakaze = ev["bakaze"]
            self.kyoku = int(ev["kyoku"])
            self.honba = int(ev.get("honba", 0))
            self.kyotaku = int(ev.get("kyotaku", 0))
            self.last_discard = None
            self.last_seat = None
            self.last_tsumo = None
            self.hand_drawn = None
            return
        if t == "tsumo":
            self.hands[a].append(ev["pai"])
            if a == me:
                self.last_tsumo = ev["pai"]
                if len(self.hands[me]) == 14:
                    self.hand_drawn = ev["pai"]
        elif t == "dahai":
            remove_tile(self.hands[a], ev["pai"])
            self.rivers[a].append(ev["pai"])
            self.last_discard = ev["pai"]
            self.last_seat = a
            if a == me:
                self.last_tsumo = None
                self.hand_drawn = None
        elif t in ("chi", "pon", "daiminkan"):
            pai = ev["pai"]
            consumed = list(ev.get("consumed") or [])
            for c in consumed:
                remove_tile(self.hands[a], c)
            self.melds[a].append({"type": t, "tiles": [pai] + consumed})
        elif t == "ankan":
            consumed = list(ev["consumed"])
            for c in consumed:
                remove_tile(self.hands[a], c)
            self.melds[a].append({"type": "ankan", "tiles": consumed})
        elif t == "kakan":
            pai = ev["pai"]
            remove_tile(self.hands[a], pai)
            for m in self.melds[a]:
                if m["type"] == "pon" and base(m["tiles"][0]) == base(pai):
                    m["type"] = "kakan"
                    m["tiles"].append(pai)
                    break
        elif t == "reach_accepted":
            self.riichi[a] = True
            self.scores[a] -= 1000
        elif t == "dora":
            self.dora.append(ev["dora_marker"])


def actual_name(d: dict) -> str | None:
    kind = d.get("kind")
    if kind in CALL_ACTION_NAME:
        return CALL_ACTION_NAME[kind]
    return d.get("action")


def _is_decision_event(ev: dict, me: int) -> bool:
    return ev.get("actor") == me and ev.get("type") in DECISION_EVENT_KINDS


def replay(paipu_path: str, me: int, live_rows: list[dict], max_gap: float,
           top_n: int = 5):
    doc_obj = paipu.load(paipu_path, me)
    doc = doc_obj.result()
    decisions = doc.get("decisions") or []
    mjai = doc_obj.mjai
    sim = TrackerLike(me)
    lm = LiveModel()
    engine = MiaiEngine(seat=0, top_k=48)
    out_rows = []
    di = 0
    t_start = time.perf_counter()
    # 先对齐：时间偏移 + 每个决策对应的旧 ONNX 行
    offset = compare_live.estimate_live_offset(decisions, live_rows, max_gap)
    all_ts = [r["frame_ts"] for r in live_rows]
    align = []
    for d in decisions:
        kind = d.get("kind")
        expect = "call" if kind in CALL_KINDS else "advice"
        row = None
        gap = None
        if kind in SELF_KINDS | CALL_KINDS and d.get("abs_t"):
            row, gap = compare_live._find_matching_row(
                live_rows, all_ts, float(d["abs_t"]) + offset, expect, max_gap)
        align.append((row, gap))
    skipped = []
    for ev in mjai:
        lm.sync(sim.state())
        sync_stats = engine.sync(lm.events)
        if _is_decision_event(ev, me):
            d = decisions[di] if di < len(decisions) else None
            kind = d.get("kind") if d else None
            evt = ev.get("type")
            ok_kind = (
                (evt == "hora" and kind in ("tsumo", "ron"))
                or (evt == "dahai" and kind in ("dahai", "riichi"))
                or evt in ("chi", "pon", "daiminkan", "ankan", "kakan") and kind == evt
            )
            if not ok_kind:
                skipped.append({"event_index": len(out_rows), "event": evt,
                                "next_decision_kind": kind, "kind": "kind_mismatch"})
                sim.update(ev)
                continue
            di += 1
            row, gap = align[di - 1]
            include_discard = kind in SELF_KINDS
            adv = None
            err = None
            enc_ms = None
            if lm.ready:
                try:
                    t0 = time.perf_counter()
                    obs, mask = lm.encode()
                    enc_ms = (time.perf_counter() - t0) * 1000.0
                    adv = engine.advice(mask, top_n=top_n)
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
            else:
                err = "live_model not ready"
            an = actual_name(d)
            cands = {}
            if adv is not None:
                if include_discard:
                    for name, q in adv.get("top") or []:
                        cands[str(name)] = float(q)
                for name, q in adv.get("special") or []:
                    cands[str(name)] = float(q)
            ranked = sorted(cands.items(), key=lambda kv: -kv[1])
            rank = next((k + 1 for k, (n, _q) in enumerate(ranked) if n == an), None)
            one = pick_one_action(adv, include_discard=include_discard) if adv else None
            onnx_action = row.get("action") if row else None
            onnx_status = row.get("status") if row else None
            agree = bool(one and onnx_action and one[0] == onnx_action)
            # 立直时显示动作可能是「立直」，而实际动作是牌名；归一化比较
            def norm_match(shown, kind_, an_):
                if shown is None:
                    return False
                if kind_ == "riichi" and shown == "立直":
                    return True
                return shown == an_
            out_rows.append({
                "i": di - 1, "t": d.get("t"), "abs_t": d.get("abs_t"),
                "kyoku": d.get("kyoku"), "kind": kind, "actual": an,
                "raw_action": d.get("action"),
                "frame": row.get("frame") if row else None,
                "gap": round(gap, 3) if gap is not None else None,
                "onnx_status": onnx_status, "onnx_action": onnx_action,
                "onnx_match_actual": norm_match(onnx_action, kind, an),
                "miai_available": adv is not None, "miai_error": err,
                "miai_top1": one, "miai_reply": adv.get("reply_name") if adv else None,
                "miai_rank": rank,
                "miai_match_actual": norm_match(one[0], kind, an) if one else False,
                "miai_top": ranked[:5],
                "rank_top1": rank == 1, "rank_top3": rank is not None and rank <= 3,
                "rank_top5": rank is not None and rank <= 5,
                "agree": agree,
                "agree_norm": agree or (kind == "riichi" and one and onnx_action
                                        and one[0] == onnx_action),
                "sync_ms": round(float(sync_stats.get("sync_ms") or 0.0), 2),
                "fed": sync_stats.get("fed"), "pending": bool(sync_stats.get("pending")),
                "fallback": sync_stats.get("fallback"),
                "encode_ms": round(enc_ms, 2) if enc_ms is not None else None,
                "advice_ms": round(float(engine.last_advice_ms or 0.0), 3),
            })
        sim.update(ev)
    if di != len(decisions):
        skipped.append({"kind": "decisions_left", "left": len(decisions) - di})
    elapsed = time.perf_counter() - t_start
    stats = compute_stats(out_rows)
    stats["n_decisions"] = len(decisions)
    stats["n_events"] = len(mjai)
    stats["offset"] = offset
    stats["elapsed_s"] = round(elapsed, 2)
    stats["skipped"] = skipped
    stats["engine_counts"] = {k: int(v) for k, v in engine.counts.items()}
    stats["engine_metrics"] = _round_metrics(engine.metrics())
    stats["engine_describe"] = engine.describe()
    engine.close()
    return {"paipu": str(paipu_path), "me": me, "stats": stats, "rows": out_rows}


def compute_stats(rows):
    st = {
        "n_compared": 0, "n_miai_available": 0, "n_miai_unavailable": 0,
        "n_onnx_matched": 0, "n_agree": 0, "n_disagree": 0,
        "miai_top1": 0, "miai_top3": 0, "miai_top5": 0,
        "miai_action_top1": 0,
        "miai_rank_top1": 0, "miai_rank_top3": 0, "miai_rank_top5": 0,
        "onnx_equal_actual": 0, "onnx_compared": 0,
        "by_kind": {}, "fallback": Counter(), "pending_frames": 0,
    }
    for r in rows:
        if r["onnx_action"] is not None:
            st["n_onnx_matched"] += 1
            st["onnx_compared"] += 1
            st["onnx_equal_actual"] += int(bool(r["onnx_match_actual"]))
        if r["miai_available"]:
            st["n_miai_available"] += 1
            st["miai_action_top1"] += int(bool(r["miai_match_actual"]))
            st["miai_top1"] += int(r["rank_top1"])
            st["miai_top3"] += int(r["rank_top3"])
            st["miai_top5"] += int(r["rank_top5"])
            st["miai_rank_top1"] += int(r["rank_top1"])
            st["miai_rank_top3"] += int(r["rank_top3"])
            st["miai_rank_top5"] += int(r["rank_top5"])
        else:
            st["n_miai_unavailable"] += 1
        if r["fallback"]:
            st["fallback"][r["fallback"]] += 1
        if r["pending"]:
            st["pending_frames"] += 1
        if r["miai_available"] and r["onnx_action"] is not None:
            st["n_compared"] += 1
            if r["agree"] or r["agree_norm"]:
                st["n_agree"] += 1
            else:
                st["n_disagree"] += 1
        k = st["by_kind"].setdefault(r["kind"], {
            "n": 0, "miai_avail": 0, "miai_match": 0, "action_top1": 0, "rank_top1": 0,
            "rank_top3": 0, "rank_top5": 0, "onnx_eq": 0, "onnx_n": 0,
            "agree": 0, "compared": 0})
        k["n"] += 1
        if r["onnx_action"] is not None:
            k["onnx_n"] += 1
            k["onnx_eq"] += int(bool(r["onnx_match_actual"]))
        if r["miai_available"]:
            k["miai_avail"] += 1
            k["miai_match"] += int(bool(r["miai_match_actual"]))
            k["action_top1"] += int(bool(r["miai_match_actual"]))
            k["rank_top1"] += int(r["rank_top1"])
            k["rank_top3"] += int(r["rank_top3"])
            k["rank_top5"] += int(r["rank_top5"])
        if r["miai_available"] and r["onnx_action"] is not None:
            k["compared"] += 1
            k["agree"] += int(r["agree"] or r["agree_norm"])
    st["fallback"] = dict(st["fallback"])
    return st


def _round_metrics(m):
    out = {}
    for k, v in m.items():
        if isinstance(v, dict) and "p50" in v:
            out[k] = {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                      for kk, vv in v.items()}
        elif isinstance(v, dict):
            out[k] = {kk: {k2: (round(v2, 3) if isinstance(v2, float) else v2)
                           for k2, v2 in vv.items()} for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--me", type=int, required=True)
    ap.add_argument("--live-jsonl", default="")
    ap.add_argument("--live-pad-before", type=float, default=120.0)
    ap.add_argument("--live-pad-after", type=float, default=60.0)
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    live_rows = []
    if a.live_jsonl:
        rows = compare_live.load_live(a.live_jsonl)
        doc = paipu.load(a.paipu, a.me).result()
        ts = [float(d["abs_t"]) for d in (doc.get("decisions") or []) if d.get("abs_t")]
        if ts:
            lo, hi = min(ts) - a.live_pad_before, max(ts) + a.live_pad_after
            live_rows = [r for r in rows if lo <= r["frame_ts"] <= hi]
    res = replay(a.paipu, a.me, live_rows, a.max_gap, a.top_n)
    print(json.dumps(res["stats"], ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print("written", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
