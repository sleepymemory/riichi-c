"""Mortal ONNX 建议引擎：局面 state dict → 打牌建议。

用法：
  python3 -m tools.advisor.suggest --paipu tools/advisor/data/paipu/game1.json --me 3
  python3 -m tools.advisor.suggest --paipu ... --me 3 --limit 10 --top 3

也作为库用：
  eng, sess = load()
  adv = suggest_state(eng, sess, state)   # -> {"top": [("3p", 0.42), ...], "special": [...]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.advisor import bridge, paipu

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SO = ROOT / "build" / "librp.so"
DEFAULT_MODEL = ROOT / "release" / "riichi_dagger_v4.onnx"


def load(so: str | Path = DEFAULT_SO, model: str | Path = DEFAULT_MODEL):
    import onnxruntime as ort
    eng = bridge.Engine(str(so), 4)
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    return eng, sess


def _tile_name(i: int) -> str:
    if i >= 34:
        return ("5mr", "5pr", "5sr")[i - 34]
    return bridge.tile_str(i)


def suggest_state(eng, sess, state: dict, top: int = 5) -> dict:
    obs, mask, _ = bridge.encode_state(eng, state)
    x = obs[None].astype(np.float32)
    q = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    q = np.asarray(q, dtype=np.float32)

    legal = [i for i in range(37) if mask[i]]
    legal.sort(key=lambda i: -float(q[i]))
    out = {
        "top": [(_tile_name(i), float(q[i])) for i in legal[:top]],
        "special": [],
        "qmap": {_tile_name(i): float(q[i]) for i in legal},
        "q_all": [float(x) for x in q],
        "mask": [int(x) for x in mask],
        "q_span": float(q[legal[0]] - q[legal[-1]]) if legal else 0.0,
    }
    for i, name in ((37, "立直"), (38, "吃"), (39, "吃"), (40, "吃"), (41, "碰"),
                    (42, "杠"), (43, "和了"), (44, "九种九牌"), (45, "过")):
        if mask[i]:
            out["special"].append((name, float(q[i])))
    return out


def run_paipu(path: str, me: int, top: int, limit: int) -> None:
    p = paipu.load(path, me, None)
    decisions = [d for d in p.result()["decisions"] if d["kind"] == "dahai"]
    eng, sess = load()
    n = hit = 0
    shown = 0
    for d in decisions:
        state = d["state"]
        adv = suggest_state(eng, sess, state, top=top)
        if not adv["top"]:
            continue
        pred = adv["top"][0][0]
        n += 1
        ok = pred == d["action"]
        hit += ok
        shown += 1
        if shown <= limit:
            tops = " ".join(f"{t}:{q:+.3f}" for t, q in adv["top"])
            print(f"t={d['t']:7.2f} kyoku{d['kyoku']} 实际 {d['action']:4s} | 建议 {pred:4s} "
                  f"{'✓' if ok else '✗'}  [{tops}]")
    print(f"[suggest] dahai {n} 个，top1 与实际一致 {hit}/{n} = {hit/max(1,n):.1%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paipu", required=True)
    ap.add_argument("--me", type=int, default=3)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--limit", type=int, default=12)
    a = ap.parse_args(argv)
    run_paipu(a.paipu, a.me, a.top, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
