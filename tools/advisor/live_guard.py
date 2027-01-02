#!/usr/bin/env python3
"""悬浮窗识别看门狗：监督 live_watch 子进程，卡死就杀并重启。

检查两层：
1) 子进程退出（异常/被杀）-> 立即重启。
2) 子进程还活着但心跳文件超过 --stale 秒没更新（OCR 卡死、模型死锁、
   signal 都进不去）-> 杀掉整个子进程并重启。
另外会记录录制帧的新鲜度；帧停了不重启识别进程，只写日志，由
rec_watch.py 负责重启 Windows 录制器。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def frame_age(win_dir: Path) -> float | None:
    """最新 f*.jpg 的时间戳到现在的秒数；用文件名里的毫秒时间戳。"""
    newest = None
    try:
        with os.scandir(win_dir) as it:
            for e in it:
                name = e.name
                if not (name.startswith("f") and name.endswith(".jpg")):
                    continue
                parts = name[:-4].split("_", 1)
                if len(parts) < 2 or not parts[1].isdigit():
                    continue
                ts = int(parts[1]) / 1000.0
                if newest is None or ts > newest:
                    newest = ts
    except OSError:
        return None
    if newest is None:
        return None
    return max(0.0, time.time() - newest)


def heartbeat_ts(path: Path) -> tuple[float | None, dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return float(data.get("ts")), data
    except Exception:  # noqa: BLE001
        return None, {}


def heartbeat_age(path: Path, last_ts: float | None, now: float) -> tuple[float | None, float | None]:
    """返回 (age, 新的 last_ts)。

    live_watch 用 写临时文件 + os.replace 原子更新心跳；在 WSL 的 /mnt/c
    (drvfs) 上替换瞬间另一进程可能短暂看到 FileNotFoundError（实测约
    0.1% 次读取）。一次读失败不能当成心跳丢失：沿用上次成功读到的时间戳，
    让调用方只有在真正超时（或从未读到心跳）时才处理。
    """
    ts, _ = heartbeat_ts(path)
    if ts is not None:
        last_ts = ts
    age = None if last_ts is None else now - last_ts
    return age, last_ts


def watch_cmd(win_dir, out, heartbeat, *, jsonl: str = "",
              engine: str = "onnx", miai_topk: int = 48,
              frame_timeout: float = 8.0,
              live_interval: float = 0.25) -> list[str]:
    """构建 live_watch 的 argv（纯函数，便于离线测试参数透传）。"""
    cmd = [
        sys.executable, "-m", "tools.advisor.live_watch",
        "--win-dir", str(win_dir), "--out", str(out),
        "--heartbeat", str(heartbeat), "--frame-timeout", str(frame_timeout),
        "--interval", str(live_interval),
    ]
    if jsonl:
        cmd += ["--jsonl", jsonl]
    if engine != "onnx":
        cmd += ["--engine", engine]
        if miai_topk != 48:
            cmd += ["--miai-topk", str(miai_topk)]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win-dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--jsonl", default="")
    ap.add_argument("--heartbeat", default="")
    ap.add_argument("--log", default=str(ROOT / "tools/advisor/data/live/live_guard.log"))
    ap.add_argument("--child-log",
                    default=str(ROOT / "tools/advisor/data/live/live_watch_guard_child.log"))
    ap.add_argument("--stale", type=float, default=12.0)
    ap.add_argument("--grace", type=float, default=12.0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--live-interval", type=float, default=0.25)
    ap.add_argument("--frame-timeout", type=float, default=8.0)
    ap.add_argument("--frame-stale", type=float, default=15.0)
    ap.add_argument("--engine", choices=("onnx", "miai", "shadow"), default="onnx",
                    help="传给 live_watch 的建议引擎（默认 onnx，旧行为不变）")
    ap.add_argument("--miai-topk", type=int, default=48,
                    help="MIAI top-k（仅 --engine miai/shadow 时传给 live_watch）")
    a = ap.parse_args(argv)

    win_dir = Path(a.win_dir)
    out = Path(a.out) if a.out else win_dir.parent / "live_advice.json"
    hb = Path(a.heartbeat) if a.heartbeat else out.with_name(out.stem + "_heartbeat.json")
    log_path = Path(a.log)
    child_log_path = Path(a.child_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_log_path.parent.mkdir(parents=True, exist_ok=True)
    child_log = child_log_path.open("a", encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print("[live_guard] " + line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    stop = {"v": False}

    def on_stop(_signum, _frame):
        stop["v"] = True

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)

    proc: subprocess.Popen | None = None
    started_at = 0.0
    last_frame_warn = 0.0
    last_hb_warn = 0.0
    last_hb_ts: float | None = None
    restarts = 0

    def launch() -> subprocess.Popen:
        nonlocal restarts, last_hb_ts
        last_hb_ts = None
        try:
            hb.unlink()
        except FileNotFoundError:
            pass
        cmd = watch_cmd(
            win_dir, out, hb, jsonl=a.jsonl, engine=a.engine,
            miai_topk=a.miai_topk, frame_timeout=a.frame_timeout,
            live_interval=a.live_interval)
        restarts += 1
        log(f"launch #{restarts}: {' '.join(cmd)}")
        return subprocess.Popen(cmd, cwd=str(ROOT), stdout=child_log,
                                stderr=subprocess.STDOUT)

    try:
        proc = launch()
        started_at = time.time()
        while not stop["v"]:
            now = time.time()
            if proc.poll() is not None:
                log(f"child exited code={proc.returncode}; restarting")
                proc = launch()
                started_at = now
            hb_age, last_hb_ts = heartbeat_age(hb, last_hb_ts, now)
            # 启动宽限期内心跳还没来是正常的（模型加载/首帧识别）。
            if now - started_at > a.grace and (hb_age is None or hb_age > a.stale):
                age_s = "missing" if hb_age is None else f"{hb_age:.1f}"
                log(f"heartbeat stale (age={age_s}) > {a.stale}s; killing child")
                try:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3)
                except Exception as exc:  # noqa: BLE001
                    log(f"kill failed: {type(exc).__name__}: {exc}")
                proc = launch()
                started_at = time.time()
                last_hb_warn = now
            elif hb_age is not None and hb_age > a.stale and now - last_hb_warn > 10:
                log(f"heartbeat warning age={hb_age:.1f}s")
                last_hb_warn = now

            fa = frame_age(win_dir)
            if fa is not None and fa > a.frame_stale and now - last_frame_warn > 30:
                log(f"recording frames stale for {fa:.1f}s "
                    f"(rec_watch should restart win_rec)")
                last_frame_warn = now
            time.sleep(a.interval)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:
                    pass
        child_log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
