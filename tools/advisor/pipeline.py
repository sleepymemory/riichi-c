"""一条命令跑完：雀魂牌谱 + 截图会话 → 每帧的 auto 标签。

用法：
  python3 -m tools.advisor.pipeline paipu.json --session data/session_xxx --me 2
  python3 -m tools.advisor.pipeline paipu.json --session ... --me 2 --apply

- 默认 dry-run：只打印对齐结果，不写文件；
- --apply：把 auto 状态写进 sidecar（不覆盖已有 label），随后 review.py 打开就是预填状态；
- 每个状态都用 librp.so 编码验证（找不到 .so 时跳过验证，只提示）。

输出：
  <session>/auto/auto.json   全部对齐结果（含每局 offset、置信度）
  <session>/frames/fNNNN.json  更新 auto/action/auto_meta（--apply）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.advisor import align, paipu, session


def _engine():
    try:
        from tools.advisor import bridge
        so = Path(__file__).resolve().parents[2] / "build" / "librp.so"
        if not so.exists():
            return None, f"缺少 {so}，跳过编码验证"
        return bridge.Engine(str(so), 4), ""
    except Exception as e:  # noqa: BLE001
        return None, f"bridge 初始化失败（跳过编码验证）: {e}"


def run(paipu_path: str, sess: str | Path, me: int, offset: float | None = None,
        apply: bool = False, start: float | None = None, wide: bool = False,
        auto_offset: bool = False) -> dict:
    p = paipu.load(paipu_path, me, start)
    sess = Path(sess)
    frames = align.load_frames(sess)
    if not frames:
        raise SystemExit(f"{sess} 里没有带 ts 的帧（先跑 capture.py）")
    decisions = p.result()["decisions"]
    if not decisions:
        raise SystemExit(f"座位 {me} 没有任何决策：检查 --me（0..3）是否是你自己的座位")

    if offset is not None:
        offsets = {k: {"offset": offset, "score": 1.0, "n": 0}
                   for k in sorted({int(d["kyoku"]) for d in decisions})}
    elif auto_offset:
        disc = [float(d["abs_t"]) for d in decisions if d.get("kind") == "dahai"]
        est = None
        # 优先用整桌识别结果自校准（局数+余牌+手牌多重集对齐牌谱），失败再退回图像法。
        try:
            from tools.advisor.ocr.offset import estimate_session
            ocr_est = estimate_session(sess, paipu_path, me, step=3)
            if ocr_est.get("n_frames", 0) >= 15:
                # pipeline 的 offset 约定：event_abs + offset ≈ frame_ts（frame 在事件之前）
                est = {"offset": round(-float(ocr_est["delta"]), 3),
                       "n_match": int(round(ocr_est.get("hand_exact_ratio", 0.0)
                                            * ocr_est["n_frames"])),
                       "n_events": ocr_est["n_frames"],
                       "ratio": ocr_est.get("hand_exact_ratio", 0.0),
                       "spread": 0.0,
                       "method": "ocr"}
                print(f"[pipeline] 识别自校准 delta={ocr_est['delta']:+.2f}s"
                      f"（手牌全等 {ocr_est.get('hand_exact_ratio')}，"
                      f"置信 {ocr_est.get('confidence')}）")
        except Exception as exc:  # pragma: no cover - 环境缺模型时退回图像法
            print(f"[pipeline] 识别自校准不可用：{exc}")
        if est is None:
            est = align.estimate_offset(sess, disc)
        print(f"[pipeline] 自动估偏移 {est['offset']:+.2f}s"
              f"（命中 {est['n_match']}/{est['n_events']}，一致性 {est['ratio']}，"
              f"离散 {est['spread']}s）")
        offsets = {k: {"offset": est["offset"], "score": max(est["ratio"], 0.3),
                       "n": est["n_match"]}
                   for k in sorted({int(d["kyoku"]) for d in decisions})}
    else:
        # 实时录屏：帧时间戳与牌谱 time 同一台机器/同一时钟，偏移默认 0。
        # 时钟不同步时用 --auto-offset（河牌区图像变化定标）。
        offsets = {k: {"offset": 0.0, "score": 1.0, "n": 0}
                   for k in sorted({int(d["kyoku"]) for d in decisions})}
    rows = align.assign(decisions, frames, offsets)
    summ = align.summary(rows, offsets)

    eng, eng_msg = _engine()
    n_ok = n_bad = 0
    for r in rows:
        r["encode"] = None
        if r["frame"] is None or eng is None:
            continue
        try:
            obs, mask, _ = bridge_encode(eng, r["decision"]["state"])
            r["encode"] = [int(obs.shape[0]), int(obs.shape[1])]
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            r["encode"] = f"ERR {e}"
            n_bad += 1
    summ["encode_ok"] = n_ok
    summ["encode_bad"] = n_bad
    if eng_msg:
        summ["encode_note"] = eng_msg

    if apply:
        out_dir = sess / "auto"
        out_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for r in rows:
            if r["frame"] is None or r.get("conf", 0) < 0.2:
                continue
            idx = int(r["frame"])
            payload = session.load_sidecar(sess, idx)
            if payload.get("label"):
                continue  # 人工标过的帧不动
            payload["auto"] = r["decision"]["state"]
            payload["action"] = r["decision"]["action"]
            payload["auto_meta"] = {
                "source": "paipu",
                "uuid": (p.head or {}).get("uuid"),
                "kind": r["decision"]["kind"],
                "t": r["decision"]["t"],
                "gap": r["gap"],
                "conf": r["conf"],
                "offset": r["offset"],
            }
            session.save_sidecar(sess, idx, payload)
            written += 1
        summ["written"] = written
        (out_dir / "auto.json").write_text(
            json.dumps({"summary": summ,
                        "rows": [{"frame": r["frame"], **r["decision"]} for r in rows]},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[pipeline] 写入 {written} 个 sidecar → {sess}")
        print(f"[pipeline] 明细 → {out_dir / 'auto.json'}")

    return {"summary": summ, "rows": rows, "warnings": p.warnings}


def bridge_encode(eng, state: dict):
    from tools.advisor import bridge
    return bridge.encode_state(eng, state)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="雀魂牌谱 → 截图 auto 标签")
    ap.add_argument("paipu")
    ap.add_argument("--session", required=True)
    ap.add_argument("--me", type=int, default=0, help="自己的座位 0..3（牌谱里的绝对座位）")
    ap.add_argument("--offset", type=float, default=None, help="手动指定秒偏移（秒）；不给则默认 0")
    ap.add_argument("--start", type=float, default=None, help="覆盖 head.start_time（unix 秒）")
    ap.add_argument("--apply", action="store_true", help="写入 sidecar（默认只看不写）")
    ap.add_argument("--wide", action="store_true", help="已废弃：兼容旧命令保留")
    ap.add_argument("--auto-offset", action="store_true", help="自动估偏移（仅录播/时钟不同步时用）")
    args = ap.parse_args(argv)

    res = run(args.paipu, args.session, args.me, args.offset, args.apply, args.start,
              args.wide, args.auto_offset)
    s = res["summary"]
    print(f"[pipeline] 决策 {s['n_decisions']}，匹配 {s['n_matched']}，未匹配 {s['n_unmatched']}，"
          f"平均置信 {s['mean_conf']}")
    for k, v in s["offsets"].items():
        print(f"  kyoku {k}: offset={v['offset']:+.2f}s score={v['score']:.2f} n={v['n']}")
    if s.get("encode_note"):
        print(f"  ! {s['encode_note']}")
    if s.get("encode_ok") or s.get("encode_bad"):
        print(f"  编码验证：ok={s.get('encode_ok', 0)} bad={s.get('encode_bad', 0)}")
    for w in res["warnings"][:10]:
        print(f"  ! {w}")
    for r in res["rows"][:15]:
        d = r["decision"]
        print(f"  t={d['t']:7.2f} {d['kind']:9s} {d['action']:4s} → "
              f"{('f%04d' % r['frame']) if r['frame'] is not None else '  --  '} "
              f"gap={r['gap']} conf={r['conf']}")
    if not args.apply:
        print("[pipeline] dry-run（加 --apply 写入 sidecar）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
