#!/usr/bin/env python3
"""外部监视牌桌：读录制帧 → OCR/Tracker → 模型建议 → JSON（供悬浮窗读取）。

只读 win_rec 目录里的 jpg（通过目录扫描，避免与录制器争用 index.txt），
不接触游戏进程、不注入、不点击、不联网。

用法：
  python3 -m tools.advisor.live_watch --win-dir /mnt/c/Users/Guoch/dsh_sessions/ms-2026-12-15-1950 \
      --out /mnt/c/Users/Guoch/dsh_sessions/live_advice.json
  python3 -m tools.advisor.live_watch --image path/to/frame.jpg --once --out /tmp/live.json

说明：
- 只在「自己合计 14 张牌」时给打牌建议；其余时刻输出 waiting（不显示旧建议）。
- 副露识别目前不完整，有副露时仍会按已识别的副露尝试，并在 warnings 里提示。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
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

# 连续多少帧「非牌桌」后清空 Tracker + LiveModel。结果画面/局间/录制断档时
# 旧状态不能带进下一局；连续 2 帧才 reset，避免单帧误判或动画闪烁误清。
NONTABLE_RESET_FRAMES = 2


def _now():
    """计时起点；任何计时异常都返回 None，不能影响主流程。"""
    try:
        return time.perf_counter()
    except Exception:  # noqa: BLE001
        return None


def _elapsed_ms(start):
    """从计时起点到现在的毫秒数；计时失败返回 None。"""
    if start is None:
        return None
    try:
        return (time.perf_counter() - start) * 1000.0
    except Exception:  # noqa: BLE001
        return None


def _timing_add(timing: dict, key: str, start) -> None:
    v = _elapsed_ms(start)
    if v is not None:
        try:
            timing[key] = round(float(v), 3)
        except Exception:  # noqa: BLE001
            pass


def latest_frame(win_dir: Path):
    """返回 (jpg路径, frame_ms, 状态)。状态: frame / stopped / none。

    用目录扫描而不是反复读 index.txt：win_rec.ps1 正在追加 index.txt，
    两边同时打开会有 Windows 文件共享冲突，曾导致录制器退出。
    """
    if (win_dir / "stop.flag").exists():
        return None, None, "stopped"
    best = None
    try:
        with os.scandir(win_dir) as it:
            for e in it:
                name = e.name
                if not (name.startswith("f") and name.endswith(".jpg")):
                    continue
                head = name[1:].split("_", 1)[0]
                if not head.isdigit():
                    continue
                seq = int(head)
                if best is None or seq > best[0]:
                    stem = name[:-4].split("_", 1)
                    ms = int(stem[1]) if len(stem) > 1 and stem[1].isdigit() else None
                    best = (seq, Path(e.path), ms)
    except OSError:
        return None, None, "none"
    if best is None:
        return None, None, "none"
    return best[1], best[2], "frame"


def atomic_write(path: Path, payload: dict) -> None:
    """原子写。Windows 悬浮窗可能正打开着目标文件，重试避开读锁。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=1)
    tmp = path.with_name(path.name + ".tmp")
    last_exc = None
    for _ in range(20):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05)
    # 最后仍被占用：退回原地覆盖，保证建议不中断（读取方会忽略坏 JSON）。
    try:
        path.write_text(data, encoding="utf-8")
    except OSError:
        if last_exc is not None:
            raise last_exc
        raise


def write_heartbeat(path: Path | None, **fields) -> None:
    if path is None:
        return
    try:
        atomic_write(path, {"ts": time.time(), "pid": os.getpid(), **fields})
    except Exception:  # noqa: BLE001
        pass


def summarize(st: dict, res: dict) -> dict:
    return {
        "bakaze": st.get("bakaze"),
        "jikaze": st.get("jikaze"),
        "riichi": st.get("riichi"),
        "kyoku": st.get("kyoku"),
        "honba": st.get("honba"),
        "kyotaku": st.get("kyotaku"),
        "scores": st.get("scores"),
        "dora": st.get("dora"),
        "hand": st.get("hand"),
        "hand_len": len(st.get("hand") or []),
        "melds": [[len(m.get("tiles") or []) for m in seat] for seat in (st.get("melds") or [])],
        "rivers": [len(x) for x in (st.get("rivers") or [])],
        "wall_left": st.get("wall_left"),
        "phase": st.get("phase"),
        "last_discard": st.get("last_discard"),
        "last_discard_seat": st.get("last_discard_seat"),
        "hand_confidence": res.get("hand_confidence"),
    }


def pick_one_action(adv: dict, include_discard: bool = True):
    """从模型全部合法动作中取 q 最大的一个（与模型贪心决策一致）。

    adv["top"] 是合法弃牌（已按 q 降序），adv["special"] 是立直/鸣牌/和了/过等。
    悬浮窗只展示最终一个动作，不再列出 top-k。
    """
    best = {}

    def add(name, q):
        name = str(name)
        q = float(q)
        if name not in best or q > best[name]:
            best[name] = q

    if include_discard:
        for name, q in adv.get("top") or []:
            add(name, q)
    for name, q in adv.get("special") or []:
        add(name, q)
    if not best:
        return None
    name, q = max(best.items(), key=lambda kv: kv[1])
    return [name, round(q, 3)]


def reach_declaration_discard(live_model, sess):
    """模型首选立直时，补算宣言舍牌（Mortal 先 reach，再在受限 mask 里选舍牌）。

    在事件流末尾补一条 reach 事件重放到临时 ModelState 再编码，取受限弃牌
    mask 的 top1。任何失败都返回 None，不影响主建议。
    """
    try:
        obs, mask = live_model.encode_with([{"type": "reach", "actor": live_model.me}])
        adv = suggest.suggest_obs(sess, obs, mask, top=1)
        top = adv.get("top") or []
        if top:
            return [str(top[0][0]), round(float(top[0][1]), 3)]
    except Exception:  # noqa: BLE001
        return None
    return None


def _round_items(items, n: int = 5):
    return [[str(name), round(float(q), 4)] for name, q in (items or [])[:n]]


def miai_log_block(adv: dict | None, onnx_adv: dict | None, include_discard: bool,
                   sync_stats: dict | None = None, advice_ms: float | None = None,
                   fallback: str | None = None) -> dict:
    """shadow 日志里 MIAI 与 ONNX 的对比块（不进入 live_advice.json）。"""
    mt = pick_one_action(adv, include_discard=include_discard) if adv else None
    ot = pick_one_action(onnx_adv, include_discard=include_discard) if onnx_adv else None
    block = {
        "available": adv is not None,
        "top1": mt,
        "onnx_top1": ot,
        "agree": bool(mt and ot and mt[0] == ot[0]),
        "top": _round_items((adv or {}).get("top"), 5),
        "special": _round_items((adv or {}).get("special"), 9),
        "legal_calls": sorted({str(n) for n, _q in (adv or {}).get("special") or []
                               if str(n) in ("吃", "碰", "杠", "和了")}),
    }
    if adv is not None:
        block["reply"] = adv.get("reply_name")
        block["chosen_action"] = adv.get("chosen_action")
        top = adv.get("top") or []
        block["confidence"] = round(float(top[0][1]), 4) if top else None
    if sync_stats is not None:
        block["sync_ms"] = round(float(sync_stats.get("sync_ms") or 0.0), 2)
        block["fed"] = sync_stats.get("fed")
        block["pending"] = bool(sync_stats.get("pending"))
    if advice_ms is not None:
        block["advice_ms"] = round(float(advice_ms), 3)
    if not fallback and sync_stats is not None:
        fallback = sync_stats.get("fallback")
    if fallback:
        block["fallback"] = fallback
    return block


def choose_advice(miai, engine_mode: str, sess, obs, mask, include_discard: bool,
                  sync_stats: dict | None = None, timings: dict | None = None):
    """按 --engine 选显示用 advice，并返回 (advice, 日志对比块, 实际引擎)。

    onnx 模式不调用 MIAI；miai 模式 MIAI 不可用/异常时 fallback 到 ONNX；
    shadow 模式显示始终用 ONNX，仅额外计算 MIAI 做对比。
    """
    adv = None
    miai_adv = None
    miai_ms = None
    fallback = None
    used = "onnx"
    def _set_timing(key, ms):
        if timings is not None and ms is not None:
            try:
                timings[key] = ms
            except Exception:  # noqa: BLE001
                pass

    if miai is not None and engine_mode == "miai":
        t0 = _now()
        try:
            miai_adv = miai.advice(mask, top_n=5)
        except Exception as exc:  # noqa: BLE001 - MIAI 永不阻断建议
            miai_adv = None
            fallback = f"miai_error: {type(exc).__name__}: {exc}"
        miai_ms = _elapsed_ms(t0)
        _set_timing("miai_adv_ms", miai_ms)
        if miai_adv is not None:
            adv = miai_adv
            used = "miai"
        elif fallback is None:
            fallback = "miai_unavailable"
    if adv is None:
        t0 = _now()
        try:
            adv = suggest.suggest_obs(sess, obs, mask, top=1)
        finally:
            _set_timing("onnx_ms", _elapsed_ms(t0))
    if miai is not None and engine_mode == "shadow":
        t0 = _now()
        try:
            miai_adv = miai.advice(mask, top_n=5)
        except Exception as exc:  # noqa: BLE001
            miai_adv = None
            fallback = f"miai_error: {type(exc).__name__}: {exc}"
        miai_ms = _elapsed_ms(t0)
        _set_timing("miai_adv_ms", miai_ms)
        if miai_adv is None and fallback is None:
            fallback = "miai_unavailable"
    comp = None
    if miai is not None and engine_mode != "onnx":
        onnx_adv = adv if (engine_mode == "shadow" or used == "onnx") else None
        comp = miai_log_block(miai_adv, onnx_adv, include_discard, sync_stats,
                              miai_ms, fallback)
        comp["used"] = used
    return adv, comp, used


def short_hand_call_window(state: dict, raw_hand, self_melds) -> bool:
    """对手弃牌瞬间手牌 OCR 偶尔少认 1 张（12 张），但 state 手牌仍为 13 张。

    2027-01-02 19:43:41 南3：唯一一张恢复为 13 张的帧被 0.25s 轮询跳过，
    整段只看到 12 张 → 漏掉 8p 的吃窗口。此时模型手牌仍来自 state（13 张），
    只要副露数一致、state 总数为 13，就继续按 call 窗口判断，不再直接
    落到 ``hand+meld=12`` 的 waiting。
    """
    state_hand = state.get("hand") or []
    state_melds = (state.get("melds") or [[]])[0]
    return (len(self_melds) == len(state_melds)
            and len(state_hand) + 3 * len(state_melds) == 13
            and len(raw_hand) == len(state_hand) - 1)


def make_payload(status: str, tr: Tracker | None, frame: Path | None, frame_ms, session: str,
                 top=None, special=None, warnings=None, extra: str = "",
                 legal_calls=None, riichi_discard=None) -> dict:
    res = (tr.last_result if tr is not None else None) or {}
    st = (tr.state if tr is not None and tr.state is not None else {}) or {}
    return {
        "ts": time.time(),
        "status": status,
        "session": session,
        "frame": frame.name if frame else None,
        "frame_ms": frame_ms,
        "table": bool(res.get("table")),
        "top": top or [],
        "special": special or [],
        "legal_calls": legal_calls or [],
        "riichi_discard": riichi_discard or [],
        "warnings": warnings or [],
        "extra": extra,
        "state": summarize(st, res) if st else {},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win-dir", default="", help="win_rec 会话目录（含 f*.jpg）")
    ap.add_argument("--image", default="", help="单张图片（调试/评测）")
    ap.add_argument("--out", default="", help="建议 JSON 输出路径")
    ap.add_argument("--jsonl", default="", help="额外记录 advice 的 JSONL")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--heartbeat", default="",
                    help="心跳 JSON；看门狗用它判断 live_watch 是否卡死")
    ap.add_argument("--frame-timeout", type=float, default=8.0,
                    help="单帧识别硬超时（秒）；超时写 error 并重建 Tracker")
    ap.add_argument("--hand-model", default=None)
    ap.add_argument("--tile-model", default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--engine", choices=("onnx", "miai", "shadow"), default="onnx",
                    help="建议引擎：onnx=旧路径（默认，完全不变）；miai=用 MIAI 原生引擎；"
                         "shadow=显示仍用 ONNX，同时计算 MIAI 并写入 JSONL 对比")
    ap.add_argument("--miai-topk", type=int, default=48,
                    help="MIAI 每步保留的 top-k 动作数（映射/日志用，默认 48）")
    a = ap.parse_args(argv)

    if a.image:
        win_dir = None
        out = Path(a.out) if a.out else Path(__file__).resolve().parent / "data" / "live" / "live_advice.json"
    else:
        if not a.win_dir:
            ap.error("需要 --win-dir 或 --image")
        win_dir = Path(a.win_dir)
        out = Path(a.out) if a.out else win_dir.parent / "live_advice.json"

    tr = Tracker(a.hand_model, a.tile_model)
    nontable_run = 0
    live_model = LiveModel()
    sess = suggest.load_session()
    miai = None
    if a.engine != "onnx":
        try:
            from tools.advisor.miai_engine import MiaiEngine
            miai = MiaiEngine(seat=0, top_k=a.miai_topk)
            print(f"[live_watch] MIAI engine ready (mode={a.engine})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[live_watch] MIAI init failed; staying on ONNX: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            miai = None
    # 引擎初始化失败也保留用户选择的模式：显示继续走 ONNX，但日志要留下
    # fallback 记录，便于实盘统计 MIAI 可用性（不影响旧 onnx 默认行为）。
    engine_mode = a.engine
    session = win_dir.name if win_dir else "image"
    last_name = None
    last_new = time.time()
    last_status = None
    last_write = 0.0
    log_path = Path(a.jsonl) if a.jsonl else None
    hb_path = (Path(a.heartbeat) if a.heartbeat
               else out.with_name(out.stem + "_heartbeat.json"))

    def process(frame: Path, frame_ms, info: str = "") -> dict:
        nonlocal tr, nontable_run, last_status, last_write
        t_frame = _now()
        timing = {}
        t_stage = _now()
        arr = np.asarray(L.norm_image(Image.open(frame).convert("RGB")))
        tr.update(arr)
        _timing_add(timing, "ocr_ms", t_stage)
        res = tr.last_result or {}
        if not res.get("table"):
            nontable_run += 1
            if nontable_run == NONTABLE_RESET_FRAMES:
                # 结果画面 / 局间 / 录制断档后的非桌 gap：旧 Tracker 与 LiveModel
                # 状态会带进下一局（旧 live 在 g4 曾因此整局 model not synchronized）。
                # 每段连续非桌只 reset 一次；回到牌桌后再重新累计。
                tr = Tracker(a.hand_model, a.tile_model)
                live_model.reset()
                res = {}
        else:
            nontable_run = 0
        raw_hand = sorted(res.get("hand") or [])
        self_melds = (res.get("melds") or {}).get("self") or []
        total = len(raw_hand) + 3 * len(self_melds)
        state = tr.state or {}
        t_stage = _now()
        live_model.sync(state)
        _timing_add(timing, "lm_ms", t_stage)
        miai_sync = None
        if miai is not None:
            t_stage = _now()
            try:
                miai_sync = miai.sync(live_model.events)
            except Exception as exc:  # noqa: BLE001 - 防御：MIAI 同步失败不能中断 live
                miai_sync = {"ok": False, "fed": 0, "events": 0, "pending": True,
                             "disabled": False,
                             "fallback": f"sync_error: {type(exc).__name__}: {exc}"}
            finally:
                _timing_add(timing, "miai_sync_ms", t_stage)
        stage_times = {}
        comp = None
        warnings = []
        if live_model.error:
            warnings.append(f"model sync: {live_model.error}")
        if live_model.warnings and live_model.ready:
            warnings.extend(dict.fromkeys(live_model.warnings[-2:]))
        if self_melds:
            warnings.append("melds detected; OCR meld changes need two consistent frames")

        if not res.get("table"):
            payload = make_payload("waiting", tr, frame, frame_ms, session, warnings=warnings,
                                   extra="not a table frame")
        elif total not in (13, 14) and not short_hand_call_window(state, raw_hand, self_melds):
            payload = make_payload("waiting", tr, frame, frame_ms, session, warnings=warnings,
                                   extra=f"hand+meld={total}, not 13/14")
        elif live_model.error:
            # 本帧同步失败：模型已回滚到上一帧状态，而 Tracker 状态是新的；
            # 此时 encode 出来的建议对应旧手牌（本次事故里一直建议已打出的
            # 1s）。绝不能用旧模型顶替，等后续帧同步成功再自动恢复。
            payload = make_payload("waiting", tr, frame, frame_ms, session, warnings=warnings,
                                   extra="model out of sync; waiting for OCR recovery")
        elif not live_model.ready:
            # 还没建好模型（如起手 14 张但 dora 指示牌还没识别出来）：是开局
            # 过渡帧，不是错误；等 dora/手牌齐了自动启动。
            payload = make_payload("waiting", tr, frame, frame_ms, session, warnings=warnings,
                                   extra="model not ready yet; waiting for start info")
        elif total == 13 or short_hand_call_window(state, raw_hand, self_melds):
            state_hand = state.get("hand") or []
            state_melds = (state.get("melds") or [[]])[0]
            last_seat = state.get("last_discard_seat")
            recent = (tr.last_discard_ts is not None
                      and time.time() - tr.last_discard_ts < 8.0)
            short_ok = (total == 12 and len(raw_hand) == len(state_hand) - 1)
            if (state.get("last_discard") and last_seat not in (None, 0) and recent
                    and (raw_hand == state_hand or short_ok)
                    and len(self_melds) == len(state_melds)):
                try:
                    if not live_model.ready:
                        raise RuntimeError(live_model.error or "model not synchronized")
                    obs, mask = live_model.encode()
                    adv, comp, _used = choose_advice(
                        miai, engine_mode, sess, obs, mask, include_discard=False,
                        sync_stats=miai_sync, timings=stage_times)
                    call_legal = any(bool(mask[i]) for i in range(38, 45))
                    one = pick_one_action(adv, include_discard=False)
                    # 鸣牌窗口显示模型对「碰/吃/杠/和了/过」的首选；过也是正常建议，
                    # 用户需要同时看到「碰」和「过」，由模型的评分决定。
                    legal_calls = sorted({str(name) for name, _q in (adv.get("special") or [])
                                          if str(name) in ("吃", "碰", "杠", "和了")})
                    if call_legal and one:
                        payload = make_payload(
                            "call", tr, frame, frame_ms, session,
                            special=[one], warnings=warnings, extra="call window",
                            legal_calls=legal_calls)
                    else:
                        payload = make_payload("waiting_turn", tr, frame, frame_ms, session,
                                               warnings=warnings,
                                               extra="waiting for your draw (13 tiles)")
                except Exception as exc:  # noqa: BLE001
                    payload = make_payload("error", tr, frame, frame_ms, session, warnings=warnings,
                                           extra=f"{type(exc).__name__}: {exc}")
            else:
                payload = make_payload("waiting_turn", tr, frame, frame_ms, session, warnings=warnings,
                                       extra="waiting for your draw (13 tiles)")
        else:
            state_hand = state.get("hand") or []
            state_melds = (state.get("melds") or [[]])[0]
            state_total = len(state_hand) + 3 * len(state_melds)
            if (raw_hand != state_hand or len(self_melds) != len(state_melds)
                    or state_total != 14):
                payload = make_payload("stabilizing", tr, frame, frame_ms, session, warnings=warnings,
                                       extra="hand/meld not stable yet")
            else:
                try:
                    if not live_model.ready:
                        raise RuntimeError(live_model.error or "model not synchronized")
                    obs, mask = live_model.encode()
                    adv, comp, _used = choose_advice(
                        miai, engine_mode, sess, obs, mask, include_discard=True,
                        sync_stats=miai_sync, timings=stage_times)
                    one = pick_one_action(adv)
                    if one is None:
                        payload = make_payload("waiting_turn", tr, frame, frame_ms, session,
                                               warnings=warnings,
                                               extra="no legal action yet (state stabilizing)")
                    else:
                        riichi_discard = None
                        extra = ""
                        if one[0] == "立直":
                            # Mortal 先选立直、下一步再选宣言舍牌；这里补算
                            # 宣言时该打哪张，悬浮窗显示“立直 + 舍牌”。
                            riichi_discard = reach_declaration_discard(live_model, sess)
                            if riichi_discard:
                                extra = f"立直宣言: 打 {riichi_discard[0]}"
                        payload = make_payload(
                            "advice", tr, frame, frame_ms, session,
                            top=[one], special=[], warnings=warnings,
                            extra=extra, riichi_discard=riichi_discard)
                except Exception as exc:  # noqa: BLE001
                    payload = make_payload("error", tr, frame, frame_ms, session, warnings=warnings,
                                           extra=f"{type(exc).__name__}: {exc}")

        for key in ("onnx_ms", "miai_adv_ms"):
            try:
                if key in stage_times:
                    timing[key] = round(float(stage_times[key]), 3)
            except Exception:  # noqa: BLE001
                pass
        atomic_write(out, payload)
        last_write = time.time()
        # 整帧耗时：从 process 开始到 live_advice.json 原子写入完成；
        # 不包含本行 JSONL 追加与终端打印（避免把日志 IO 算进建议延迟）。
        _timing_add(timing, "total_ms", t_frame)
        if payload["status"] != last_status:
            print(f"[live_watch] {time.strftime('%H:%M:%S')} {payload['status']} "
                  f"{payload.get('extra', '')} warnings={payload.get('warnings')} "
                  f"top={payload.get('top')}", flush=True)
            last_status = payload["status"]
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if payload["status"] in ("advice", "call"):
                row = dict(payload)
            else:
                row = {k: payload.get(k) for k in
                       ("ts", "status", "session", "frame", "frame_ms", "extra")}
            if engine_mode != "onnx":
                row["engine"] = engine_mode
                if comp is not None:
                    row["miai"] = comp
                elif miai is None:
                    row["miai"] = {"available": False, "fallback": "init_failed"}
                elif miai_sync is not None:
                    row["miai"] = {
                        "sync_ms": round(float(miai_sync.get("sync_ms") or 0.0), 2),
                        "fed": miai_sync.get("fed"),
                        "events": miai_sync.get("events"),
                        "pending": bool(miai_sync.get("pending")),
                        "disabled": bool(miai_sync.get("disabled")),
                        "fallback": miai_sync.get("fallback"),
                    }
            # 决策行与非决策行都记 timing（无对应阶段时该键省略；计时失败时
            # 也不能阻断行写入/建议显示）。
            try:
                row["timing"] = timing
            except Exception:  # noqa: BLE001
                pass
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return payload

    if a.image:
        frame = Path(a.image)
        payload = process(frame, None)
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return 0

    print(f"[live_watch] watching {win_dir} -> {out}", flush=True)
    while True:
        cycle_start = time.monotonic()
        frame, frame_ms, state = latest_frame(win_dir)
        if state == "frame" and frame is not None and frame.name != last_name:
            last_name = frame.name
            last_new = time.time()
            try:
                if a.frame_timeout and a.frame_timeout > 0 and hasattr(signal, "SIGALRM"):
                    def _on_alarm(_signum, _frame):
                        raise TimeoutError(f"frame timeout {a.frame_timeout}s")
                    old_handler = signal.signal(signal.SIGALRM, _on_alarm)
                    signal.setitimer(signal.ITIMER_REAL, a.frame_timeout)
                    try:
                        process(frame, frame_ms)
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                        signal.signal(signal.SIGALRM, old_handler)
                else:
                    process(frame, frame_ms)
            except TimeoutError as exc:
                # 硬超时：可能是识别/模型异常组合；重建 Tracker 防止半更新状态
                # 延续到下一帧。看门狗另有心跳，用于连 signal 都进不去的死锁。
                tr = Tracker(a.hand_model, a.tile_model)
                nontable_run = 0
                live_model.reset()
                if miai is not None:
                    try:
                        miai.reset()
                    except Exception:  # noqa: BLE001
                        pass
                payload = make_payload("error", tr, frame, frame_ms, session,
                                       extra=f"frame timeout: {exc}")
                atomic_write(out, payload)
                last_write = time.time()
                last_status = "error"
                print(f"[live_watch] {time.strftime('%H:%M:%S')} error {payload['extra']}",
                      flush=True)
            except Exception as exc:  # noqa: BLE001
                # 单帧坏图/异常不应退出进程；记录错误并继续下一帧。
                payload = make_payload("error", tr, frame, frame_ms, session,
                                       extra=f"{type(exc).__name__}: {exc}")
                atomic_write(out, payload)
                last_write = time.time()
                last_status = "error"
                print(f"[live_watch] {time.strftime('%H:%M:%S')} error {payload['extra']}",
                      flush=True)
        elif state == "stopped":
            if last_status != "stopped" or time.time() - last_write > 2:
                payload = make_payload("stopped", tr, None, None, session, extra="recorder stopped")
                atomic_write(out, payload)
                last_status = "stopped"
                last_write = time.time()
                print("[live_watch] recorder stopped", flush=True)
        elif time.time() - last_new > 3 and last_status != "waiting":
            # 录制卡住/窗口丢失时不要在悬浮窗里保留旧建议；无论此前是
            # waiting_turn 还是 advice，都要切到等待态。
            payload = make_payload("waiting", tr, None, None, session, extra="no new frame")
            atomic_write(out, payload)
            last_status = "waiting"
            last_write = time.time()
            print("[live_watch] no new frame; waiting", flush=True)

        write_heartbeat(hb_path, frame=last_name, state=state, last_status=last_status,
                        last_new=last_new)
        if a.once:
            return 0
        # interval 是循环周期而不是额外 sleep：识别本身已耗时，不能识别完
        # 再固定睡 0.5s，否则鸣牌/建议响应会被平白拖慢一倍。
        time.sleep(max(0.05, a.interval - (time.monotonic() - cycle_start)))


if __name__ == "__main__":
    raise SystemExit(main())
