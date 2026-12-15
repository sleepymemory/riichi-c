#!/usr/bin/env python3
"""录制看门狗：每 30s 检查 win_rec.ps1 是否在写帧，停了就重启并记录。

规则：
- 状态里出现 last=stop（录制自然结束，或 ctl stop 写入）时记录并退出，绝不重启。
- 只有 recorder 进程消失或长时间没有新帧时才重启。
- --once 只检查一轮，便于验证；不会主动启动录制。

WSL 路径可用环境变量覆盖：WIN_USER / PS_EXE / WIN_REC_CTL / WIN_REC_BASE。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WIN_USER = os.environ.get("WIN_USER", "Guoch")
PS = os.environ.get(
    "PS_EXE", "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
)
CTL = os.environ.get(
    "WIN_REC_CTL",
    rf"C:\Users\{WIN_USER}\AppData\Local\Temp\win_rec_ctl.ps1",
)
BASE = Path(
    os.environ.get("WIN_REC_BASE", rf"/mnt/c/Users/{WIN_USER}/dsh_sessions")
)
LOG = Path(__file__).resolve().parent / "data" / "rec_watch.log"
PERIOD = 250


def ctl(action: str, extra: list[str] | None = None) -> str:
    args = [PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", CTL, "-Action", action]
    if extra:
        args += extra
    r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    return (r.stdout or r.stderr or "").strip()


def parse_status(s: str) -> dict:
    """解析 `key=value key=value`；value 可以包含空格（如 last=stop ...）。"""
    out = {}
    matches = list(re.finditer(r"(?:^|\s)(\w+)=", s))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(s)
        out[m.group(1)] = s[m.end() : end].strip()
    return out


def log_line(line: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    once = "--once" in sys.argv[1:]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    last_count = -1
    last_change = time.time()
    while True:
        now = datetime.now().strftime("%H:%M:%S")
        st = ctl("status")
        d = parse_status(st)
        frames = int(d.get("frames", 0)) if d.get("frames", "").isdigit() else 0
        dirv = d.get("dir", "")
        procs = int(d.get("procs", 0)) if d.get("procs", "").isdigit() else 0
        alive = d.get("alive", "False").lower() == "true"
        last = d.get("last", "")
        if frames != last_count:
            last_count = frames
            last_change = time.time()
        stale = time.time() - last_change
        line = (
            f"{now} dir={dirv} frames={frames} procs={procs} alive={alive} "
            f"stale={int(stale)}s last={last[:40]!r}"
        )
        # 明确停止：自然结束（win_rec.ps1 写 stop）或 ctl stop 写入的 stop。
        if last == "stop" or last.startswith("stop "):
            line += "  -> STOP: recorder is stopped; watcher exiting"
            log_line(line)
            return 0
        # 状态命令失败时不要凭空结果去重启。
        if "frames" not in d:
            line += "  -> NO STATUS: no action"
            log_line(line)
            if once:
                return 1
            time.sleep(30)
            continue
        if procs == 0 or stale > 25:
            if not dirv:
                dirv = str(BASE / ("ms-" + datetime.now().strftime("%Y-%m-%d-%H%M")))
            r = ctl("start", ["-Dir", dirv, "-PeriodMs", str(PERIOD)])
            line += "  -> RESTART: " + r.replace("\n", " | ")[:180]
            last_change = time.time()
        log_line(line)
        if once:
            return 0
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
