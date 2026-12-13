"""对牌谱里每个「我方决策」预计算模型建议（q 值 top-k）。

产出 JSON：
  {"decisions": {"<decision index>": {i,t,kyoku,kind,actual,top:[[tile,q],...],ok,margin}},
   "stats": {n, hit, rate}}

用法：
  python3 -m tools.advisor.advice tools/advisor/data/paipu/game1.json --me 3 \
      --out tools/advisor/data/paipu/game1.advice.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.advisor import paipu, suggest


def compute(paipu_path: str, me: int, top: int = 3) -> dict:
    doc = paipu.load(paipu_path, me, None).result()
    eng, sess = suggest.load()
    decisions: dict[str, dict] = {}
    n = hit = 0
    for i, d in enumerate(doc["decisions"]):
        if d["kind"] not in ("dahai", "riichi"):
            continue
        adv = suggest.suggest_state(eng, sess, d["state"], top=top)
        if not adv["top"]:
            continue
        tops = [[t, round(float(q), 4)] for t, q in adv["top"]]
        actual = d["action"]
        ok = tops[0][0] == actual
        qmap = adv.get("qmap") or {}
        qa = qmap.get(actual)
        delta = round(float(qa) - tops[0][1], 4) if qa is not None else None
        n += 1
        hit += int(ok)
        decisions[str(i)] = {
            "i": i, "t": round(float(d["t"]), 3), "kyoku": d["kyoku"],
            "kind": d["kind"], "actual": actual, "top": tops, "ok": ok,
            "margin": round(float(tops[0][1] - tops[1][1]), 4) if len(tops) > 1 else None,
            "delta": delta,
            "moqie": bool((d.get("extra") or {}).get("moqie")),
        }
    return {"decisions": decisions,
            "stats": {"n": n, "hit": hit, "rate": round(hit / n, 4) if n else 0.0}}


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
        print(f"[advice] {st['hit']}/{st['n']} = {st['rate']:.1%} → {a.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
