#!/usr/bin/env python3
"""录制看门狗：每 30s 检查 win_rec.ps1 是否在写帧，停了就重启并记录。

C:\\Users\\Guoch\\... 映射到 /mnt/c/Users/Guoch/...
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PS = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
CTL = r"C:\Users\Guoch\AppData\Local\Temp\win_rec_ctl.ps1"
BASE = Path("/mnt/c/Users/Guoch/dsh_sessions")
LOG = Path(__file__).resolve().parent / "data" / "rec_watch.log"
PERIOD = 500


def ctl(action: str, extra: list[str] | None = None) -> str:
    args = [PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", CTL, "-Action", action]
    if extra:
        args += extra
    r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    return (r.stdout or r.stderr or "").strip()


def parse_status(s: str) -> dict:
    out = {}
    for part in s.split():
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    session_dir = ""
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
        if frames != last_count:
            last_count = frames
            last_change = time.time()
        stale = time.time() - last_change
        line = f"{now} dir={dirv} frames={frames} procs={procs} alive={alive} stale={int(stale)}s"
        if procs == 0 or stale > 25:
            if not dirv:
                dirv = str(BASE / ("ms-" + datetime.now().strftime("%Y-%m-%d-%H%M")))
            r = ctl("start", ["-Dir", dirv, "-PeriodMs", str(PERIOD)])
            line += "  -> RESTART: " + r.replace("\n", " | ")[:180]
            last_change = time.time()
        LOG.write_text(LOG.read_text(encoding="utf-8", errors="replace") + line + "\n" if LOG.exists() else line + "\n", encoding="utf-8")
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
