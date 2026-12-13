"""对牌谱里每个「我方决策」预计算模型建议（q 值）。

覆盖：打牌/立直（top-k 弃牌）与 吃/碰/杠（与「过」比较）。

产出 JSON：
  {"decisions": {"<decision index>": {i,t,kyoku,kind,actual,top:[[tile,q],...],ok,delta,...}},
   "stats": {n, hit, rate, n_call, hit_call}}

用法：
  python3 -m tools.advisor.advice tools/advisor/data/paipu/game1.json --me 3 \
      --out tools/advisor/data/paipu/game1.advice.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.advisor import paipu, suggest

# mask 下标：37 立直 38-40 吃 41 碰 42 杠 43 和 44 九种 45 过
CALL_MASK = {"chi": (38, 39, 40), "pon": (41,), "daiminkan": (42,)}
PASS = 45


def compute(paipu_path: str, me: int, top: int = 3) -> dict:
    doc = paipu.load(paipu_path, me, None).result()
    eng, sess = suggest.load()
    decisions: dict[str, dict] = {}
    n = hit = n_call = hit_call = 0
    for i, d in enumerate(doc["decisions"]):
        kind = d["kind"]
        if kind not in ("dahai", "riichi", "chi", "pon", "daiminkan"):
            continue
        st = d["state"]
        if kind in CALL_MASK:
            st = dict(st)
            st["phase"] = 3  # 鸣牌窗口：上一张弃牌可吃/碰/杠
        adv = suggest.suggest_state(eng, sess, st, top=top)
        q_all = adv.get("q_all") or []
        mask = adv.get("mask") or []
        actual = d["action"]
        if kind in CALL_MASK:
            idxs = [k for k in CALL_MASK[kind] if k < len(mask) and mask[k]]
            if not idxs:
                continue
            q_call = max(float(q_all[k]) for k in idxs)
            q_pass = float(q_all[PASS]) if len(mask) > PASS and mask[PASS] else None
            delta = (q_call - q_pass) if q_pass is not None else None
            ok = (q_call >= q_pass) if q_pass is not None else True
            n_call += 1
            hit_call += int(ok)
            decisions[str(i)] = {
                "i": i, "t": round(float(d["t"]), 3), "kyoku": d["kyoku"],
                "kind": kind, "mode": "call", "actual": actual, "ok": ok,
                "q_call": round(q_call, 4),
                "q_pass": round(q_pass, 4) if q_pass is not None else None,
                "delta": round(delta, 4) if delta is not None else None,
                "tiles": d.get("tiles"),
            }
            continue
        tops = [[t, round(float(q), 4)] for t, q in adv["top"]]
        if not tops:
            continue
        ok = tops[0][0] == actual
        qmap = adv.get("qmap") or {}
        qa = qmap.get(actual)
        delta = round(float(qa) - tops[0][1], 4) if qa is not None else None
        n += 1
        hit += int(ok)
        decisions[str(i)] = {
            "i": i, "t": round(float(d["t"]), 3), "kyoku": d["kyoku"],
            "kind": kind, "mode": "dahai", "actual": actual, "top": tops, "ok": ok,
            "margin": round(float(tops[0][1] - tops[1][1]), 4) if len(tops) > 1 else None,
            "delta": delta,
            "moqie": bool((d.get("extra") or {}).get("moqie")),
        }
    return {"decisions": decisions,
            "stats": {"n": n, "hit": hit, "rate": round(hit / n, 4) if n else 0.0,
                      "n_call": n_call, "hit_call": hit_call}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paipu")
    ap.add_argument("--me", type=int, required=True)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = compute(a.paipu, a.me, a.top)
    text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        st = out["stats"]
        print(f"[advice] 打牌 {st['hit']}/{st['n']} = {st['rate']:.1%}；"
              f"鸣牌 {st['hit_call']}/{st['n_call']} → {a.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
