#!/usr/bin/env python3
"""One-click Mahjong Soul session start/status/stop.

Ensures the OCR training recorder (win_rec + rec_watch), live advisor
(live_guard + live_watch) and the Windows overlay (live_overlay_guard) are
running. Safe to run while a session is already running: a healthy set is
left alone; a partial/stale set is stopped and replaced by a fresh session
directory. Use --force to always start a new session.

Usage (from the repo root):
    python3 -m tools.advisor.session_start            # ensure running
    python3 -m tools.advisor.session_start --force    # restart, new session
    python3 -m tools.advisor.session_start --status   # read-only status
    python3 -m tools.advisor.session_start --stop     # stop everything
    python3 -m tools.advisor.session_start --engine shadow  # MIAI shadow (display stays ONNX)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WIN_USER = "/mnt/c/Users/Guoch"
WIN_SESS = f"{WIN_USER}/dsh_sessions"          # WSL path
WIN_SESS_WIN = r"C:\Users\Guoch\dsh_sessions"   # Windows path (PowerShell args)
TMPW = f"{WIN_USER}/AppData/Local/Temp"                    # WSL path
TMPW_WIN = r"C:\Users\Guoch\AppData\Local\Temp"              # Windows path
PS = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
PY = sys.executable or "/home/process/repo/Mortal/miniconda3/bin/python3"
ADVICE = f"{WIN_SESS}/live_advice.json"
HEARTBEAT = f"{WIN_SESS}/live_advice_heartbeat.json"
LIVE_DIR = REPO / "tools/advisor/data/live"
TMP_SCRIPTS = [
    "win_rec.ps1", "win_rec_ctl.ps1", "live_overlay.ps1",
    "live_overlay_guard.ps1", "win_ws3.ps1", "win_cdp.ps1", "win_cdp_tab.ps1",
]


def _ps(args: list[str], timeout: float = 40.0) -> subprocess.CompletedProcess:
    """Run a PowerShell command; return completed process with text output."""
    return subprocess.run(
        [PS, "-NoProfile", "-ExecutionPolicy", "Bypass", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )


def _ps_out(args: list[str], timeout: float = 40.0) -> str:
    try:
        r = _ps(args, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - report any failure to caller
        return f"PS_ERROR {exc}"
    out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    return out.strip()


def _wsl_path(p: str) -> str:
    p = p.strip()
    if len(p) >= 2 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p


def _pids(module: str) -> list[int]:
    """PIDs of python processes whose cmdline contains `module`."""
    out: list[int] = []
    mine = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == mine:
            continue
        try:
            comm = Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
            if not comm.startswith("python"):
                continue
            raw = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", "replace")
        except OSError:
            continue
        if module in raw:
            out.append(pid)
    return sorted(out)


def _kill(pids: list[int], sig: int = signal.SIGTERM, wait: float = 0.0) -> list[int]:
    """Send signal to pids and return those still alive after `wait` seconds."""
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass
    if wait:
        deadline = time.time() + wait
        while time.time() < deadline:
            alive = [p for p in pids if _pid_alive(p)]
            if not alive:
                return []
            time.sleep(0.2)
    return [p for p in pids if _pid_alive(p)]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def _copy_tmp_scripts() -> list[str]:
    copied = []
    for name in TMP_SCRIPTS:
        src = REPO / "tools/advisor" / name
        dst = Path(TMPW) / name
        if not src.exists():
            continue
        try:
            if not dst.exists() or src.read_bytes() != dst.read_bytes():
                shutil.copyfile(src, dst)
                copied.append(name)
        except OSError:
            pass
    return copied


def _win_alive(name: str, cmd_fragment: str | None = None) -> list[int]:
    if cmd_fragment is None:
        cmd = (f"Get-Process -Name '{name}' -ErrorAction SilentlyContinue | "
               f"ForEach-Object {{ $_.Id }}")
    else:
        cmd = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*"
               + cmd_fragment + "*' -and $_.ProcessId -ne $PID } | ForEach-Object { $_.ProcessId }")
    out = _ps_out(["-Command", cmd], timeout=20)
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def _game_pids() -> list[int]:
    out = _ps_out(["-Command",
                   "Get-Process Jantama_MahjongSoul -ErrorAction SilentlyContinue | "
                   "ForEach-Object { $_.Id }"], timeout=20)
    return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]


def _recorder_status() -> dict:
    """Run win_rec_ctl status, parse the single 'dir=... frames=... alive=...' line."""
    out = _ps_out(["-File", TMPW_WIN + r"\win_rec_ctl.ps1", "-Action", "status"], timeout=20)
    line = next((l for l in out.splitlines() if "dir=" in l and "frames=" in l), "")
    res: dict = {"raw": out.strip(), "line": line, "dir": "", "frames": 0,
                 "alive": False, "procs": 0}
    if not line:
        return res
    for part in line.split(" last=")[0].split():
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k == "dir":
            res["dir"] = v
        elif k == "frames":
            try:
                res["frames"] = int(v)
            except ValueError:
                pass
        elif k == "alive":
            res["alive"] = v.lower() == "true"
        elif k == "procs":
            try:
                res["procs"] = int(v)
            except ValueError:
                pass
    return res


def _rec_fresh(status: dict, max_age: float = 12.0) -> float | None:
    """Age in seconds of the newest frame (index.txt mtime), or None."""
    d = status.get("dir") or ""
    if not d:
        return None
    idx = Path(_wsl_path(d)) / "index.txt"
    try:
        return max(0.0, time.time() - idx.stat().st_mtime)
    except OSError:
        return None


def _overlay_state() -> dict:
    cmd = ("$g = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' "
           "-and $_.CommandLine -like '*live_overlay_guard.ps1*' -and $_.ProcessId -ne $PID }); "
           "$w = @(Get-Process | Where-Object { $_.MainWindowTitle -eq 'Riichi Advice' }); "
           "\"guard=\" + $g.Count + \" window=\" + $w.Count + \" winpid=\" + "
           "($(if ($w.Count -gt 0) { $w[0].Id } else { 0 }))")
    out = _ps_out(["-Command", cmd], timeout=20)
    res = {"guard": 0, "window": 0, "winpid": 0, "raw": out.strip()}
    for part in out.split():
        if "=" in part:
            k, v = part.split("=", 1)
            if k in res and v.isdigit():
                res[k] = int(v)
    return res


def _advice_state() -> dict:
    adv = _read_json(ADVICE)
    hb = _read_json(HEARTBEAT)
    now = time.time()
    hb_age = (now - float(hb["ts"])) if isinstance(hb.get("ts"), (int, float)) else None
    adv_age = (now - float(adv.get("ts"))) if isinstance(adv.get("ts"), (int, float)) else None
    return {
        "advice_status": adv.get("status", ""),
        "advice_age": round(adv_age, 1) if adv_age is not None else None,
        "heartbeat_age": round(hb_age, 1) if hb_age is not None else None,
        "session": adv.get("session", ""),
        "table": adv.get("table", False),
    }


def _healthy(state: dict) -> bool:
    return bool(state["rec_pids"] and state["guard_pids"] and state["watch_pids"]
                and state["rec"].get("alive") and state["rec"].get("frames", 0) > 0
                and (state["rec_age"] is not None and state["rec_age"] <= 12)
                and state["adv"]["heartbeat_age"] is not None
                and state["adv"]["heartbeat_age"] <= 12
                and state["overlay"]["window"] > 0)


def _gather() -> dict:
    rec = _recorder_status()
    return {
        "rec_pids": _pids("tools.advisor.rec_watch"),
        "guard_pids": _pids("tools.advisor.live_guard"),
        "watch_pids": _pids("tools.advisor.live_watch"),
        "rec": rec,
        "rec_age": _rec_fresh(rec),
        "adv": _advice_state(),
        "overlay": _overlay_state(),
        "game_pids": _game_pids(),
    }


def _print_state(state: dict, prefix: str = "") -> None:
    print(f"{prefix}game_pids={state['game_pids']}")
    print(f"{prefix}rec_watch={state['rec_pids']} live_guard={state['guard_pids']} "
          f"live_watch={state['watch_pids']}")
    print(f"{prefix}recorder alive={state['rec'].get('alive')} procs={state['rec'].get('procs')} "
          f"frames={state['rec'].get('frames')} age={state['rec_age']} dir={state['rec'].get('dir')}")
    print(f"{prefix}live status={state['adv']['advice_status']} age={state['adv']['advice_age']} "
          f"heartbeat_age={state['adv']['heartbeat_age']} session={state['adv']['session']}")
    print(f"{prefix}overlay {state['overlay'].get('raw')}")


def _stop_all() -> None:
    # 1) live_guard (it terminates its live_watch child) then leftover live_watch
    gp = _pids("tools.advisor.live_guard")
    if gp:
        _kill(gp, signal.SIGTERM, wait=4.0)
        _kill([p for p in gp if _pid_alive(p)], signal.SIGKILL)
    wp = _pids("tools.advisor.live_watch")
    if wp:
        _kill(wp, signal.SIGTERM, wait=2.0)
        _kill([p for p in wp if _pid_alive(p)], signal.SIGKILL)
    # 2) recorder stop marker + rec_watch exit
    if (Path(TMPW) / "win_rec_ctl.ps1").exists():
        _ps(["-File", TMPW_WIN + r"\win_rec_ctl.ps1", "-Action", "stop"], timeout=20)
    rp = _pids("tools.advisor.rec_watch")
    if rp:
        # rec_watch notices `last=stop` within its 10s poll; force after a short grace
        deadline = time.time() + 4.0
        while time.time() < deadline and any(_pid_alive(p) for p in rp):
            time.sleep(0.2)
        _kill([p for p in rp if _pid_alive(p)], signal.SIGTERM, wait=1.0)
        _kill([p for p in rp if _pid_alive(p)], signal.SIGKILL)
    # 3) overlay: ask guard to exit, then close window without it being relaunched
    touch = Path(ADVICE + ".closed")
    try:
        touch.write_text("stop\n")
    except OSError:
        pass
    time.sleep(2.5)
    g = _win_alive("powershell.exe", "live_overlay_guard.ps1")
    if g:
        for pid in g:
            _ps_out(["-Command", f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue"],
                    timeout=10)
    _ps_out(["-Command",
             "Get-Process | Where-Object { $_.MainWindowTitle -eq 'Riichi Advice' } | "
             "Stop-Process -Force -ErrorAction SilentlyContinue"], timeout=10)
    print("stopped live_guard/live_watch, recorder/rec_watch, overlay")


def _start_overlay_if_missing() -> bool:
    st = _overlay_state()
    if st["guard"] > 0 and st["window"] > 0:
        return False
    # Remove a stale `.closed` marker so a new guard does not exit immediately.
    try:
        Path(ADVICE + ".closed").unlink()
    except OSError:
        pass
    if st["guard"] > 0 and st["window"] == 0:
        # Guard exists but window is gone: it should respawn the window within 2s.
        time.sleep(3)
        st = _overlay_state()
        if st["window"] > 0:
            return False
    cmd = ("Start-Process powershell.exe -WindowStyle Hidden -ArgumentList "
           "'-NoProfile','-ExecutionPolicy','Bypass','-File',"
           "'C:\\Users\\Guoch\\AppData\\Local\\Temp\\live_overlay_guard.ps1',"
           "'-Path','C:\\Users\\Guoch\\dsh_sessions\\live_advice.json',"
           "'-Script','C:\\Users\\Guoch\\AppData\\Local\\Temp\\live_overlay.ps1'")
    _ps_out(["-Command", cmd], timeout=20)
    return True


def _guard_cmd(win_dir: str, jsonl: str, engine: str = "onnx") -> list[str]:
    """Build the live_guard argv. Default engine keeps the old command unchanged.

    Non-onnx engines are appended so live_guard forwards them to live_watch.
    """
    cmd = [PY, "-u", "-m", "tools.advisor.live_guard",
           "--win-dir", win_dir, "--out", ADVICE, "--jsonl", jsonl]
    if engine != "onnx":
        cmd += ["--engine", engine]
    return cmd


def _fresh_start(session: str | None, engine: str = "onnx") -> tuple[str, int, int]:
    _stop_all()
    _copy_tmp_scripts()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    if session:
        sid = session
    else:
        sid = "ms-" + _dt.datetime.now().strftime("%Y-%m-%d-%H%M")
        base = sid
        n = 2
        while (Path(WIN_SESS) / sid).exists():
            sid = f"{base}-{n}"
            n += 1
    win_dir = WIN_SESS_WIN + "\\" + sid
    _ps_out(["-File", TMPW_WIN + r"\win_rec_ctl.ps1", "-Action", "start",
             "-Dir", win_dir, "-PeriodMs", "250", "-Seconds", "21600"], timeout=40)
    rec = _recorder_status()
    if not rec.get("alive"):
        print("ERROR: recorder did not start; status: " + str(rec.get("raw")))
        return sid, 0, 0
    out_log = open(LIVE_DIR / "rec_watch.out", "ab")
    rec_proc = subprocess.Popen(
        [PY, "-u", "-m", "tools.advisor.rec_watch"], cwd=str(REPO),
        stdin=subprocess.DEVNULL, stdout=out_log, stderr=subprocess.STDOUT,
        start_new_session=True)
    guard_log = open(LIVE_DIR / "live_guard.out", "ab")
    jsonl = str(LIVE_DIR / f"advice-live-{_dt.datetime.now():%Y%m%d}.jsonl")
    guard_proc = subprocess.Popen(
        _guard_cmd(_wsl_path(win_dir), jsonl, engine),
        cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=guard_log,
        stderr=subprocess.STDOUT, start_new_session=True)
    _start_overlay_if_missing()
    print(f"started session={sid} rec_watch={rec_proc.pid} live_guard={guard_proc.pid}")
    return sid, rec_proc.pid, guard_proc.pid


def _report(prefix: str = "") -> dict:
    state = _gather()
    _print_state(state, prefix)
    return state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mahjong Soul session recorder + advisor + overlay")
    ap.add_argument("--force", action="store_true", help="restart with a new session directory")
    ap.add_argument("--session", default="", help="session directory name (default ms-YYYY-MM-DD-HHMM)")
    ap.add_argument("--status", action="store_true", help="print read-only status")
    ap.add_argument("--stop", action="store_true", help="stop recorder, advisor and overlay")
    ap.add_argument("--engine", choices=("onnx", "miai", "shadow"), default="onnx",
                    help="live_watch 建议引擎（默认 onnx；旧行为不变）")
    args = ap.parse_args(argv)

    if args.status:
        _report()
        return 0
    if args.stop:
        _stop_all()
        return 0

    if not Path(PS).exists():
        print("ERROR: PowerShell not found at " + PS)
        return 2
    _copy_tmp_scripts()
    state = _gather()
    if not state["game_pids"]:
        print("ERROR: 雀魂(Jantama_MahjongSoul.exe) 未运行，请先启动游戏再运行本脚本")
        _print_state(state, "  ")
        return 2

    if args.force:
        _fresh_start(args.session or None, args.engine)
    elif _healthy(state):
        if args.engine != "onnx":
            print("already running; leaving services untouched "
                  f"(use --force to restart with --engine {args.engine})")
        else:
            print("already running; leaving services untouched (use --force to restart)")
    else:
        _print_state(state, "before: ")
        _fresh_start(args.session or None, args.engine)

    # wait for live_watch to write fresh advice/heartbeat
    deadline = time.time() + 15.0
    while time.time() < deadline:
        st = _gather()
        if st["adv"]["heartbeat_age"] is not None and st["adv"]["heartbeat_age"] <= 12:
            break
        time.sleep(1.0)
    state = _report("final: ")
    ok = _healthy(state)
    if ok:
        print(f"READY session={state['adv']['session']} "
              f"live={state['adv']['advice_status']}")
    else:
        print("NOT READY: one of recorder/live_watch/overlay is not healthy; see status above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
