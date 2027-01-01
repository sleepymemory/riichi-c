#!/usr/bin/env python3
"""离线全帧重放：真实录制帧 → OCR/Tracker → LiveModel → ONNX + MIAI(shadow)。

与 ``live_watch.py`` 的 process() 同流程、同 payload，但不写 live_advice.json、
不启动录制/悬浮窗/网络；逐帧记录状态、MIAI shadow 对比块和各阶段耗时，用于
离线验证 MIAI 接入实时管线（默认 --engine shadow：显示仍为 ONNX）。

用法：
  PYTHONPATH=. OMP_NUM_THREADS=2 nice -n 10 \
    python3 -m tools.advisor.miai_frame_replay \
      --session /mnt/c/Users/Guoch/dsh_sessions/ms-2027-01-01-2121 \
      --from-line 15912 --to-line 22220 \
      --jsonl /tmp/miai_frame_g2.jsonl --summary /tmp/miai_frame_g2.jsonl.summary.json

index.txt 行号为 1-based（含首尾）。每帧所有阶段都计时，单帧异常只记 error 并继续；
MIAI 的任何失败由 MiaiEngine 内部处理（fallback 到 ONNX，不抛出）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.advisor import suggest
from tools.advisor.live import Tracker
from tools.advisor.live_model import LiveModel
from tools.advisor.ocr import layout as L
from tools.advisor.live_watch import (NONTABLE_RESET_FRAMES, miai_log_block,
                                      make_payload, pick_one_action)
from tools.advisor.miai_engine import MiaiEngine


def parse_index(session_dir: Path):
    frames = []
    for line in (session_dir / "index.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        ts, ms, w, h, name = parts[0], int(parts[1]), parts[2], parts[3], parts[4]
        frames.append((ts, ms, name))
    return frames


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def lat_stats(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "p50": round(pct(vals, 50), 3),
        "p95": round(pct(vals, 95), 3),
        "p99": round(pct(vals, 99), 3),
        "max": round(max(vals), 3),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="录制会话目录（含 index.txt 与 f*.jpg）")
    ap.add_argument("--from-line", type=int, default=1, help="index.txt 起始行（1-based，含）")
    ap.add_argument("--to-line", type=int, default=0, help="index.txt 结束行（1-based，含）；0=到末尾")
    ap.add_argument("--jsonl", required=True, help="逐帧输出 JSONL（schema 兼容 compare_live.load_live）")
    ap.add_argument("--summary", default="", help="汇总 JSON 路径（默认 <jsonl>.summary.json）")
    ap.add_argument("--engine", choices=("onnx", "shadow"), default="shadow",
                    help="shadow=同时算 MIAI 并记录对比；onnx=只跑旧路径（用于 OCR/耗时对照）")
    ap.add_argument("--miai-topk", type=int, default=48)
    ap.add_argument("--progress-every", type=int, default=200)
    ap.add_argument("--out-live", action="store_true",
                    help="额外按 live_watch 同格式原子写每帧 payload（仅用于离线验证，别指向 live_advice.json）")
    a = ap.parse_args(argv)

    session_dir = Path(a.session)
    jsonl_path = Path(a.jsonl)
    summary_path = Path(a.summary) if a.summary else Path(str(jsonl_path) + ".summary.json")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    all_frames = parse_index(session_dir)
    to_line = a.to_line if a.to_line > 0 else len(all_frames)
    frames = all_frames[a.from_line - 1:to_line]
    if not frames:
        print(f"[miai_frame_replay] no frames in range {a.from_line}..{to_line}", flush=True)
        return 2
    session_name = session_dir.name
    print(f"[miai_frame_replay] {len(frames)} frames ({a.from_line}..{to_line}) from {session_dir} "
          f"engine={a.engine} topk={a.miai_topk}", flush=True)

    tr = Tracker()
    live_model = LiveModel()
    nontable_run = 0
    sess = suggest.load_session()
    miai = MiaiEngine(seat=0, top_k=a.miai_topk) if a.engine != "onnx" else None
    started = time.perf_counter()

    counters = Counter()
    sync_counter = Counter()
    all_t = {k: [] for k in ("ocr_ms", "lm_ms", "miai_sync_ms", "total_ms")}
    dec_t = {k: [] for k in ("ocr_ms", "lm_ms", "miai_sync_ms", "onnx_ms", "miai_adv_ms", "total_ms")}
    frame_gaps = []
    prev_frame_ms = None
    prev_fed_len = 0
    unexpected = []
    out_fh = jsonl_path.open("w", encoding="utf-8")

    def last_miai_summary():
        if miai is None:
            return {}
        try:
            d = miai.describe()
            m = miai.metrics()
        except Exception as exc:  # noqa: BLE001
            return {"describe_error": f"{type(exc).__name__}: {exc}"}
        return {"describe": d, "metrics": m}

    for line_no in range(a.from_line, to_line + 1):
        ts, frame_ms, name = all_frames[line_no - 1]
        if prev_frame_ms is not None:
            frame_gaps.append(frame_ms - prev_frame_ms)
        prev_frame_ms = frame_ms
        frame_path = session_dir / name
        t0 = time.perf_counter()
        stats = {"line": line_no, "frame_ts": ts}
        comp = None
        miai_sync = None
        sync_ms = 0.0
        lm_ms = 0.0
        onnx_ms = None
        miai_adv_ms = None
        try:
            arr = np.asarray(L.norm_image(Image.open(frame_path).convert("RGB")))
            tr.update(arr)
            ocr_ms = (time.perf_counter() - t0) * 1000.0
            res = tr.last_result or {}
            if not res.get("table"):
                nontable_run += 1
                if nontable_run == NONTABLE_RESET_FRAMES:
                    # 与 live_watch 一致：结果画面/局间/录制断档后清空旧状态。
                    tr = Tracker()
                    live_model.reset()
                    res = {}
            else:
                nontable_run = 0
            raw_hand = sorted(res.get("hand") or [])
            self_melds = (res.get("melds") or {}).get("self") or []
            total = len(raw_hand) + 3 * len(self_melds)
            state = tr.state or {}
            t_lm = time.perf_counter()
            live_model.sync(state)
            lm_ms = (time.perf_counter() - t_lm) * 1000.0
            t_sync = time.perf_counter()
            if miai is not None:
                miai_sync = miai.sync(live_model.events)
                sync_ms = (time.perf_counter() - t_sync) * 1000.0
                fed_now = int(miai_sync.get("fed") or 0)
                if fed_now > prev_fed_len:
                    sync_counter["events_fed"] += fed_now - prev_fed_len
                    sync_counter["frames_with_feed"] += 1
                prev_fed_len = fed_now
                if miai_sync.get("pending"):
                    sync_counter["pending_frames"] += 1
                if miai_sync.get("disabled"):
                    sync_counter["disabled_frames"] += 1
                if miai_sync.get("fallback"):
                    sync_counter["fallback_" + str(miai_sync.get("fallback"))] += 1
            warnings = []
            if live_model.error:
                warnings.append(f"model sync: {live_model.error}")
            if live_model.warnings and live_model.ready:
                warnings.extend(dict.fromkeys(live_model.warnings[-2:]))
            if self_melds:
                warnings.append("melds detected; OCR meld changes need two consistent frames")

            def decision(include_discard: bool):
                nonlocal comp, onnx_ms, miai_adv_ms
                if not live_model.ready:
                    raise RuntimeError(live_model.error or "model not synchronized")
                obs, mask = live_model.encode()
                t_on = time.perf_counter()
                onnx_adv = suggest.suggest_obs(sess, obs, mask, top=1)
                onnx_ms = (time.perf_counter() - t_on) * 1000.0
                if miai is not None:
                    t_ma = time.perf_counter()
                    miai_adv = miai.advice(mask, top_n=5)
                    miai_adv_ms = (time.perf_counter() - t_ma) * 1000.0
                    fallback = None if miai_adv is not None else "miai_unavailable"
                    comp = miai_log_block(miai_adv, onnx_adv, include_discard, miai_sync,
                                          miai_adv_ms, fallback)
                    comp["used"] = "onnx"
                return onnx_adv, mask

            if not res.get("table"):
                payload = make_payload("waiting", tr, frame_path, frame_ms, session_name,
                                       warnings=warnings, extra="not a table frame")
            elif state.get("riichi") and bool((state.get("riichi") or [False])[0]):
                payload = make_payload("riichi", tr, frame_path, frame_ms, session_name,
                                       warnings=warnings, extra="riichi declared; model paused")
            elif total not in (13, 14):
                payload = make_payload("waiting", tr, frame_path, frame_ms, session_name,
                                       warnings=warnings, extra=f"hand+meld={total}, not 13/14")
            elif live_model.error:
                payload = make_payload("waiting", tr, frame_path, frame_ms, session_name,
                                       warnings=warnings,
                                       extra="model out of sync; waiting for OCR recovery")
            elif not live_model.ready:
                payload = make_payload("waiting", tr, frame_path, frame_ms, session_name,
                                       warnings=warnings,
                                       extra="model not ready yet; waiting for start info")
            elif total == 13:
                state_hand = state.get("hand") or []
                state_melds = (state.get("melds") or [[]])[0]
                last_seat = state.get("last_discard_seat")
                recent = (tr.last_discard_ts is not None
                          and time.time() - tr.last_discard_ts < 8.0)
                if (state.get("last_discard") and last_seat not in (None, 0) and recent
                        and raw_hand == state_hand and len(self_melds) == len(state_melds)):
                    try:
                        adv, mask = decision(False)
                        call_legal = any(bool(mask[i]) for i in range(38, 45))
                        one = pick_one_action(adv, include_discard=False)
                        legal_calls = sorted({str(nm) for nm, _q in (adv.get("special") or [])
                                              if str(nm) in ("吃", "碰", "杠", "和了")})
                        if call_legal and one:
                            payload = make_payload("call", tr, frame_path, frame_ms, session_name,
                                                   special=[one], warnings=warnings,
                                                   extra="call window", legal_calls=legal_calls)
                        else:
                            payload = make_payload("waiting_turn", tr, frame_path, frame_ms, session_name,
                                                   warnings=warnings,
                                                   extra="waiting for your draw (13 tiles)")
                    except Exception as exc:  # noqa: BLE001
                        payload = make_payload("error", tr, frame_path, frame_ms, session_name,
                                               warnings=warnings, extra=f"{type(exc).__name__}: {exc}")
                else:
                    payload = make_payload("waiting_turn", tr, frame_path, frame_ms, session_name,
                                           warnings=warnings,
                                           extra="waiting for your draw (13 tiles)")
            else:
                state_hand = state.get("hand") or []
                state_melds = (state.get("melds") or [[]])[0]
                state_total = len(state_hand) + 3 * len(state_melds)
                if (raw_hand != state_hand or len(self_melds) != len(state_melds)
                        or state_total != 14):
                    payload = make_payload("stabilizing", tr, frame_path, frame_ms, session_name,
                                           warnings=warnings,
                                           extra="hand/meld not stable yet")
                else:
                    try:
                        adv, _mask = decision(True)
                        one = pick_one_action(adv)
                        if one is None:
                            payload = make_payload("waiting_turn", tr, frame_path, frame_ms, session_name,
                                                   warnings=warnings,
                                                   extra="no legal action yet (state stabilizing)")
                        else:
                            payload = make_payload("advice", tr, frame_path, frame_ms, session_name,
                                                   top=[one], special=[], warnings=warnings)
                    except Exception as exc:  # noqa: BLE001
                        payload = make_payload("error", tr, frame_path, frame_ms, session_name,
                                               warnings=warnings, extra=f"{type(exc).__name__}: {exc}")
            if ocr_ms is None:
                ocr_ms = 0.0
        except Exception as exc:  # noqa: BLE001
            # 与 live_watch 外层兜底一致：单帧坏图/异常只记录并继续。
            unexpected.append({"line": line_no, "frame": name, "error": f"{type(exc).__name__}: {exc}"})
            if len(unexpected) > 20:
                unexpected = unexpected[-20:]
            ocr_ms = (time.perf_counter() - t0) * 1000.0
            payload = make_payload("error", tr, frame_path, frame_ms, session_name,
                                   extra=f"{type(exc).__name__}: {exc}")
            comp = None

        total_ms = (time.perf_counter() - t0) * 1000.0
        total_after = total_ms
        status = payload["status"]
        counters[status] += 1
        all_t["ocr_ms"].append(ocr_ms if ocr_ms is not None else 0.0)
        all_t["lm_ms"].append(lm_ms)
        all_t["miai_sync_ms"].append(sync_ms)
        all_t["total_ms"].append(total_ms)
        is_decision = status in ("advice", "call")
        if is_decision:
            dec_t["ocr_ms"].append(ocr_ms if ocr_ms is not None else 0.0)
            dec_t["lm_ms"].append(lm_ms)
            dec_t["miai_sync_ms"].append(sync_ms)
            dec_t["onnx_ms"].append(onnx_ms if onnx_ms is not None else 0.0)
            dec_t["miai_adv_ms"].append(miai_adv_ms if miai_adv_ms is not None else 0.0)
            dec_t["total_ms"].append(total_ms)
            if comp is not None:
                if comp.get("available"):
                    sync_counter["decisions_miai_available"] += 1
                    if comp.get("top1") and comp.get("onnx_top1"):
                        sync_counter["decisions_compared"] += 1
                        if comp.get("agree"):
                            sync_counter["decisions_agree"] += 1
                        else:
                            sync_counter["decisions_disagree"] += 1
                else:
                    sync_counter["decisions_miai_unavailable"] += 1
                if comp.get("fallback"):
                    sync_counter["decisions_fallback"] += 1

        if status in ("advice", "call"):
            row = dict(payload)
        else:
            row = {k: payload.get(k) for k in ("ts", "status", "session", "frame", "frame_ms", "extra")}
        row["engine"] = a.engine
        if comp is not None:
            row["miai"] = comp
        elif miai_sync is not None:
            row["miai"] = {
                "sync_ms": round(float(miai_sync.get("sync_ms") or 0.0), 2),
                "fed": miai_sync.get("fed"),
                "events": miai_sync.get("events"),
                "pending": bool(miai_sync.get("pending")),
                "disabled": bool(miai_sync.get("disabled")),
                "fallback": miai_sync.get("fallback"),
            }
        row["timing"] = {
            "frame_ts": ts,
            "ocr_ms": round(ocr_ms if ocr_ms is not None else 0.0, 3),
            "lm_ms": round(lm_ms, 3),
            "miai_sync_ms": round(sync_ms, 3),
            "onnx_ms": None if onnx_ms is None else round(onnx_ms, 3),
            "miai_adv_ms": None if miai_adv_ms is None else round(miai_adv_ms, 3),
            "total_ms": round(total_ms, 3),
        }
        out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (line_no - a.from_line + 1) % 100 == 0:
            out_fh.flush()

        done = line_no - a.from_line + 1
        if a.progress_every and done % a.progress_every == 0:
            el = time.perf_counter() - started
            eng = miai.metrics() if miai is not None else {}
            print(f"[miai_frame_replay] {done}/{len(frames)} line={line_no} elapsed={el:.0f}s "
                  f"avg={el / done * 1000:.0f}ms/frame statuses={dict(counters)} "
                  f"fed={sync_counter['events_fed']} agree={sync_counter['decisions_agree']}"
                  f"/{sync_counter['decisions_compared']} "
                  f"rollbacks={eng.get('rollbacks')} restore_rows={eng.get('snapshot_restores')} "
                  f"errors={eng.get('errors')}", flush=True)

    out_fh.close()
    elapsed = time.perf_counter() - started
    orig_span = (all_frames[to_line - 1][1] - all_frames[a.from_line - 1][1]) / 1000.0
    summary = {
        "session": str(session_dir),
        "from_line": a.from_line,
        "to_line": to_line,
        "n_frames": len(frames),
        "engine": a.engine,
        "elapsed_s": round(elapsed, 1),
        "original_span_s": round(orig_span, 1),
        "replay_speed_ratio": round(orig_span / elapsed, 3) if elapsed else None,
        "status_counts": dict(counters),
        "errors": dict(Counter(e["error"] for e in unexpected)),
        "unexpected_exceptions": unexpected,
        "sync_aggregate": dict(sync_counter),
        "miai_counts": ({k: int(v) for k, v in miai.counts.items()}
                        if miai is not None else {}),
        "latency_all_frames": {k: lat_stats(v) for k, v in all_t.items()},
        "latency_decision_frames": {k: lat_stats(v) for k, v in dec_t.items()},
        "frame_interval_ms": lat_stats(frame_gaps),
        "miai_final": last_miai_summary(),
        "output_jsonl": str(jsonl_path),
        "output_live": str(jsonl_path) if a.out_live else None,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[miai_frame_replay] done {len(frames)} frames in {elapsed:.1f}s "
          f"(orig span {orig_span:.1f}s); statuses={dict(counters)}; summary={summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
