"""Mortal ONNX 建议引擎：训练态 (obs, mask) → 打牌建议。

训练、复盘、实时都通过 libriichi 的 ``encode_obs`` 得到 obs/mask，再用
``suggest_obs`` 推理。``suggest_state`` 仅保留给仍在使用 C bridge 旧编码的
标注/兼容工具。

用法：
  python3 -m tools.advisor.suggest --paipu tools/advisor/data/paipu/game1.json --me 3
  python3 -m tools.advisor.suggest --paipu ... --me 3 --limit 10 --top 3

也作为库用：
  sess = load_session()
  adv = suggest_obs(sess, obs, mask)   # -> {"top": [("3p", 0.42), ...], "special": [...]}
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from tools.advisor import bridge

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SO = ROOT / "build" / "librp.so"
# 线上/复盘默认用 release 模型；可用 ADVISOR_ONNX_MODEL 临时指向其它
# 同契约 ONNX（如人类风格特调版），便于切换前对比而不改动 release 文件。
_ENV_MODEL = os.environ.get("ADVISOR_ONNX_MODEL")
DEFAULT_MODEL = Path(_ENV_MODEL) if _ENV_MODEL else ROOT / "release" / "riichi_dagger_v4.onnx"


def load_session(model: str | Path = DEFAULT_MODEL):
    import onnxruntime as ort

    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])


def load(so: str | Path = DEFAULT_SO, model: str | Path = DEFAULT_MODEL):
    eng = bridge.Engine(str(so), 4)
    sess = load_session(model)
    return eng, sess


def _tile_name(i: int) -> str:
    if i >= 34:
        return ("5mr", "5pr", "5sr")[i - 34]
    return bridge.tile_str(i)


def pack_advice(q, mask, top: int = 5) -> dict:
    """把模型 q 与合法 mask 整理成悬浮窗/报告使用的结构。"""
    q = np.asarray(q, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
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


def suggest_obs(sess, obs, mask, top: int = 5) -> dict:
    """用已经编码好的训练态 (obs, mask) 做一次推理。

    obs: [1012,34] float，mask: [46] bool；训练/复盘/实时都应走这里。
    """
    if isinstance(mask, (bytes, bytearray)):
        mask = np.frombuffer(mask, dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    x = np.asarray(obs, dtype=np.float32)[None]
    q = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    return pack_advice(q, mask, top=top)


def suggest_state(eng, sess, state: dict, top: int = 5) -> dict:
    """兼容入口：用 C bridge 编码后推理（旧路径；新代码优先用 suggest_obs）。"""
    obs, mask, _ = bridge.encode_state(eng, state)
    return suggest_obs(sess, obs, mask, top=top)


def run_paipu(path: str, me: int, top: int, limit: int) -> None:
    """牌谱逐打牌建议（与训练相同的 libriichi 特征）。"""
    from tools.advisor import advice

    out = advice.compute(path, me, top)
    decisions = [out["decisions"][k] for k in sorted(out["decisions"], key=int)
                 if out["decisions"][k].get("kind") == "dahai"
                 and out["decisions"][k].get("mode") == "dahai"]
    n = hit = shown = 0
    for d in decisions:
        tops = d.get("top") or []
        if not tops:
            continue
        pred = tops[0][0]
        n += 1
        ok = pred == d.get("actual")
        hit += int(ok)
        shown += 1
        if shown <= limit:
            text = " ".join(f"{t}:{q:+.3f}" for t, q in tops)
            print(f"t={d['t']:7.2f} kyoku{d['kyoku']} 实际 {d.get('actual', ''):4s} | "
                  f"建议 {pred:4s} {'✓' if ok else '✗'}  [{text}]")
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
