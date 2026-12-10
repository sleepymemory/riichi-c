#!/usr/bin/env python3
"""只读训练监控台 · http://<host>:3081

设计：暖纸色 + 卡片分栏，桌面/手机自适应。
安全：只实现 GET，没有任何写入/控制接口；只读取项目目录下的日志与 result.json。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

JOB_PATTERNS = [
    ("bc", r"train[./]bc\b"),
    ("distill", r"train[./]distill"),
    ("dagger-gen", r"train\.rl\.gen"),
    ("rl-cql", r"train\.rl\.train_rl"),
    ("1v3-eval", r"train\.play_vs"),
    ("rh-table", r"rh_table\.py"),
    ("train-round", r"round_.*\.sh"),
    ("ppo", r"train\.rl\.ppo"),
]

DISTILL_RE = re.compile(
    r"step=(\d+) loss=([\d.eE+-]+) hub=([\d.eE+-]+) ce=([\d.eE+-]+) "
    r"kl=([\d.eE+-]+) aux=([\d.eE+-]+) lr=([\d.eE+-]+) (\d+)样本/s"
)
EVAL_RE = re.compile(r"\[eval\] step=(\d+) top1_agree=([\d.]+) kl=([\d.]+) n=(\d+)")
GEN_RE = re.compile(r"chunk=(\d+) games=(\d+) rounds=(\d+) decisions=(\d+) ([\d.]+) 局/s (\d+) 决策/s")


def _tail_text(path: str, limit: int = 300_000) -> str:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > limit:
                f.seek(size - limit)
            data = f.read()
        return data.decode("utf-8", "replace")
    except OSError:
        return ""


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


_cpu_lock = threading.Lock()
_cpu_prev = {"t": 0.0, "us": 0}


def _read_usec(path: str) -> int:
    try:
        for line in open(path):
            if line.startswith("usage_usec"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def cpu_percent() -> float | None:
    """本容器 cgroup 的 CPU 占用（两次采样之间），% of all cores。"""
    us = _read_usec("/sys/fs/cgroup/cpu.stat")
    now = time.monotonic()
    with _cpu_lock:
        prev_t, prev_us = _cpu_prev["t"], _cpu_prev["us"]
        _cpu_prev["t"], _cpu_prev["us"] = now, us
    if not prev_us or not us or now <= prev_t:
        return None
    cores = os.cpu_count() or 1
    pct = (us - prev_us) / 1e6 / (now - prev_t) / cores * 100.0
    return max(0.0, min(100.0, pct))


def mem_info() -> tuple[float, float]:
    total = avail = 0
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k == "MemTotal":
                total = int(v.split()[0]) / 1024 ** 2
            elif k == "MemAvailable":
                avail = int(v.split()[0]) / 1024 ** 2
    except (OSError, ValueError):
        pass
    return round(total - avail, 1), round(total, 1)


def parse_distill(path: str) -> dict:
    text = _tail_text(path)
    points, evals = [], []
    for m in DISTILL_RE.finditer(text):
        points.append({"step": int(m.group(1)), "loss": float(m.group(2)),
                       "hub": float(m.group(3)), "ce": float(m.group(4)),
                       "kl": float(m.group(5)), "aux": float(m.group(6)),
                       "lr": float(m.group(7)), "sps": int(m.group(8))})
    for m in EVAL_RE.finditer(text):
        evals.append({"step": int(m.group(1)), "agree": float(m.group(2)),
                      "kl": float(m.group(3)), "n": int(m.group(4))})
    return {"name": _rel(path).replace("build/", "").replace(".log", ""),
            "points": points[-260:], "evals": evals[-30:],
            "mtime": os.path.getmtime(path) if os.path.exists(path) else 0}


def running_jobs() -> list:
    uptime = float(open("/proc/uptime").read().split()[0])
    jobs = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
            cmd = raw.decode("utf-8", "replace").strip()
            if not cmd:
                continue
            for label, pat in JOB_PATTERNS:
                if re.search(pat, cmd):
                    stat = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
                    start = float(stat[19]) / os.sysconf("SC_CLK_TCK")
                    jobs.append({"pid": int(pid), "ppid": int(stat[1]), "kind": label,
                                 "elapsed": int(uptime - start), "cmd": cmd[:200]})
                    break
        except (OSError, ValueError, IndexError):
            continue
    pids = {j["pid"] for j in jobs}
    jobs = [j for j in jobs if j["ppid"] not in pids]   # 只留主进程，过滤 dataloader worker
    for j in jobs:
        j.pop("ppid", None)
    return sorted(jobs, key=lambda j: j["elapsed"], reverse=True)


def collect_results() -> list:
    out = []
    for path in glob.glob(os.path.join(ROOT, "build", "**", "result.json"), recursive=True):
        try:
            d = json.load(open(path))
            if "avg_rank" not in d:
                continue
            kind = "异质牌桌" if "rh_table" in path else "1v3"
            out.append({
                "kind": kind,
                "path": _rel(path),
                "ts": os.path.getmtime(path),
                "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(path))),
                "avg_rank": d.get("avg_rank"), "avg_pt": d.get("avg_pt"),
                "games": d.get("games"), "rankings": d.get("rankings"),
                "student": os.path.basename(str(d.get("student", ""))),
                "teacher": os.path.basename(str(d.get("teacher", ""))),
            })
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    out.sort(key=lambda r: r["ts"], reverse=True)
    return out[:40]


def collect_runs() -> list:
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*")), key=os.path.getmtime, reverse=True)[:12]:
        if not os.path.isdir(d):
            continue
        metrics = []
        mpath = os.path.join(d, "metrics.jsonl")
        if os.path.exists(mpath):
            for line in _tail_text(mpath, 120_000).splitlines()[-200:]:
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        out.append({"name": os.path.basename(d),
                    "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(d))),
                    "metrics": metrics[-120:]})
    return out


def collect_gen_logs() -> list:
    out = []
    for path in glob.glob(os.path.join(ROOT, "build", "*", "*.log")):
        text = _tail_text(path, 80_000)
        m = list(GEN_RE.finditer(text))
        if not m:
            continue
        last = m[-1]
        out.append({"name": _rel(path), "chunk": int(last.group(1)),
                    "games": int(last.group(2)), "games_per_s": float(last.group(5)),
                    "decisions_per_s": int(last.group(6)),
                    "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(path)))})
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out[:12]


def collect_rounds() -> list:
    out = []
    for p in glob.glob(os.path.join(ROOT, "build", "rounds", "*", "progress.log")):
        text = _tail_text(p, 200_000)
        name = os.path.basename(os.path.dirname(p))
        stage, done = "开始", False
        merge_files = merge_total = 0
        for line in text.splitlines():
            m = re.search(r"stage=(\S+)", line)
            if m:
                stage = m.group(1)
            mm = re.search(r"stage=merge (?:done )?files=(\d+)/(\d+)", line)
            if mm:
                merge_files, merge_total = int(mm.group(1)), int(mm.group(2))
            if "ALL DONE" in line:
                done = True
        gen_dir = os.path.join(ROOT, "build", f"dagger_{name}")
        gen_files = sum(1 for f in glob.glob(os.path.join(gen_dir, "*", "*.json.gz"))
                        if os.path.getsize(f) > 0)
        gen_total, per = 4096, 0
        m = re.search(r" gen=(\d+) ", text)
        if m:
            gen_total = int(m.group(1))
        m = re.search(r"stage=gen procs=(\d+) per=(\d+)", text)
        if m:
            per = int(m.group(2))
        distill_total = 20000
        m = re.search(r" distill=(\d+)", text)
        if m:
            distill_total = int(m.group(1))
        m = re.search(r"stage=distill steps=(\d+)", text)
        if m:
            distill_total = int(m.group(1))
        eval_total = 0
        m = re.search(r"stage=1v3 games=(\d+)", text)
        if m:
            eval_total = int(m.group(1))
        eval_files = len(glob.glob(os.path.join(ROOT, "build", f"vs_{name}", "*.json.gz")))
        rh_total = 200
        m = re.search(r"stage=rh_table games=(\d+) procs=(\d+)", text)
        if m:
            rh_total = int(m.group(1)) * int(m.group(2))
        rh_files = len(glob.glob(os.path.join(ROOT, "build", f"rh_table_{name}", "*", "0*.jsonl")))
        dlog = os.path.join(ROOT, "build", f"distill_{name}.log")
        dstep = 0
        evals = []
        if os.path.exists(dlog):
            dtext = _tail_text(dlog, 200_000)
            mm = list(re.finditer(r"step=(\d+)", dtext))
            if mm:
                dstep = int(mm[-1].group(1))
            for em in EVAL_RE.finditer(dtext):
                evals.append({"step": int(em.group(1)), "agree": float(em.group(2)),
                              "kl": float(em.group(3))})
        out.append({"name": name, "stage": stage, "done": done,
                    "gen_files": gen_files, "gen_total": gen_total, "per": per,
                    "merge_files": merge_files, "merge_total": merge_total,
                    "distill_step": dstep, "distill_total": distill_total, "evals": evals[-40:],
                    "eval_files": eval_files, "eval_total": eval_total,
                    "rh_files": rh_files, "rh_total": rh_total,
                    "lines": text.splitlines()[-10:],
                    "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))})
    out.sort(key=lambda r: r["name"])
    return out[:4]


def _latest_bc_dir() -> str | None:
    """自动选最新的 BC/实验 run（build/bc_* / build/arm_* 里 state.json 最新的那个）。"""
    cands = []
    for p in glob.glob(os.path.join(ROOT, "build", "bc_*")) +              glob.glob(os.path.join(ROOT, "build", "arm_*")):
        st = os.path.join(p, "state.json")
        if os.path.isdir(p) and os.path.exists(st):
            cands.append((os.path.getmtime(st), p))
    return max(cands)[1] if cands else None


def collect_bc() -> dict:
    """天凤 BC 训练：自动取最新的 build/bc_* run。"""
    d = _latest_bc_dir()
    out = {"exists": False}
    if not d:
        return out
    out["name"] = os.path.basename(d)
    try:
        st_path = os.path.join(d, "state.json")
        if not os.path.exists(st_path):
            return out
        with open(st_path) as f:
            st = json.load(f)
        sp = {}
        if os.path.exists(os.path.join(d, "split.json")):
            with open(os.path.join(d, "split.json")) as f:
                sp = json.load(f)
        meta = {}
        if os.path.exists(os.path.join(d, "run_meta.json")):
            with open(os.path.join(d, "run_meta.json")) as f:
                meta = json.load(f)
        pts = []
        mp = os.path.join(d, "metrics.jsonl")
        if os.path.exists(mp):
            for ln in _tail_text(mp, 3_000_000).splitlines()[-600:]:
                try:
                    pts.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        evs = []
        vp = os.path.join(d, "val.jsonl")
        if os.path.exists(vp):
            for ln in _tail_text(vp, 600_000).splitlines()[-40:]:
                try:
                    evs.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        tot, batch = 0, 0
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
            except OSError:
                continue
            if "train.bc" in cmd:
                m = re.search(r"--total-steps\s+(\d+)", cmd); tot = int(m.group(1)) if m else 0
                m = re.search(r"--batch\s+(\d+)", cmd); batch = int(m.group(1)) if m else 0
                break
        out = {"exists": True, "name": os.path.basename(d), "state": st, "split": sp,
               "meta": meta, "points": pts[-800:], "evals": evs,
               "budget_steps": tot or 1_150_000,
               "budget_samples": (tot or 1_150_000) * (batch or 256),
               "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(st_path)))}
    except (OSError, ValueError):
        pass
    return out


def collect_ppo() -> dict:
    """在线 PPO 训练：build/rl_ppo*/train.jsonl（每 iter 一行）。"""
    out = {"exists": False}
    cands = glob.glob(os.path.join(ROOT, "build", "rl_ppo*", "train.jsonl"))
    if not cands:
        return out
    path = max(cands, key=os.path.getmtime)
    pts = []
    for ln in _tail_text(path, 2_000_000).splitlines()[-600:]:
        try:
            pts.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    if not pts:
        return out
    alive, budget = False, 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "train.rl.ppo" in cmd:
            alive = True
            m = re.search(r"--iters\s+(\d+)", cmd)
            budget = int(m.group(1)) if m else 0
            break
    cks = sorted(glob.glob(os.path.join(os.path.dirname(path), "step-*.pt")))
    return {"exists": True, "name": os.path.basename(os.path.dirname(path)),
            "points": pts, "alive": alive, "iters_budget": budget,
            "ckpts": [os.path.basename(c) for c in cks],
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(path)))}


def state() -> dict:
    distill = [d for d in (parse_distill(p) for p in glob.glob(os.path.join(ROOT, "build", "*.log")))
               if d["points"] or d["evals"]]
    distill.sort(key=lambda d: d["mtime"], reverse=True)
    for d in distill:
        d.pop("mtime", None)
    load = os.getloadavg()
    st = os.statvfs(ROOT)
    mem_used, mem_total = mem_info()
    return {
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bc": collect_bc(),
        "ppo": collect_ppo(),
        "jobs": running_jobs(),
        "distills": distill[:6],
        "gen": collect_gen_logs(),
        "results": collect_results(),
        "runs": collect_runs(),
        "rounds": collect_rounds(),
        "load": [round(x, 2) for x in load],
        "cpu_pct": cpu_percent(),
        "cpu_cores": os.cpu_count() or 1,
        "mem_used_gb": mem_used,
        "mem_total_gb": mem_total,
        "disk_free_gb": round(st.f_bavail * st.f_frsize / 1e9, 1),
        "disk_total_gb": round(st.f_blocks * st.f_frsize / 1e9, 1),
    }


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#f3ecdf">
<title>riichi-c · 训练监控</title>
<style>
  :root{
    --paper:#f3ecdf; --card:#fbf7ee; --card-2:#f7f0e2;
    --ink:#2b2621; --ink-2:#5d5345; --mute:#8b7e6b;
    --line:#e3d6c0; --line-2:#d9c9ae;
    --orange:#e0703a; --orange-2:#c95d2b; --orange-soft:#f8e2d3;
    --blue:#7f9aae; --blue-soft:#e4edf3;
    --green:#6f8f5f; --green-soft:#e6edde;
    --red:#c25b4e;
    --shadow:0 1px 0 rgba(90,66,34,.04), 0 16px 36px -26px rgba(90,66,34,.5);
    --radius:18px;
  }
  *{box-sizing:border-box}
  html{-webkit-text-size-adjust:100%}
  body{
    margin:0;color:var(--ink);overflow-x:hidden;
    font:14px/1.6 "Noto Sans SC","Source Han Sans SC","PingFang SC","Microsoft YaHei",system-ui,-apple-system,sans-serif;
    background:
      radial-gradient(1200px 600px at 85% -10%, #fbf4e6 0%, transparent 60%),
      radial-gradient(900px 500px at -10% 10%, #f7efe0 0%, transparent 55%),
      var(--paper);
    background-attachment:fixed;
  }
  a{color:var(--orange-2);text-decoration:none}
  .wrap{max-width:1280px;margin:0 auto;padding:22px 22px 60px}

  /* ---------- masthead ---------- */
  .masthead{display:flex;align-items:flex-end;justify-content:space-between;gap:18px;flex-wrap:wrap;
    padding:8px 2px 20px;border-bottom:1px solid var(--line)}
  .brand{display:flex;align-items:center;gap:12px;min-width:0}
  .mark{width:38px;height:38px;border-radius:11px;background:var(--ink);display:grid;place-items:center;flex:none}
  .mark svg{width:22px;height:22px}
  .wordmark{font-size:20px;font-weight:800;letter-spacing:-.02em;line-height:1}
  .wordmark small{display:block;margin-top:5px;font-size:10.5px;font-weight:600;letter-spacing:.18em;
    text-transform:uppercase;color:var(--mute)}
  .chips{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}
  .chip{display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:999px;
    background:rgba(255,255,255,.55);border:1px solid var(--line);font-size:12px;color:var(--ink-2);
    backdrop-filter:blur(4px);white-space:nowrap}
  .dot{width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 0 4px var(--green-soft)}
  .dot.off{background:var(--mute);box-shadow:0 0 0 4px #e9e1d2}
  .dot.pulse{animation:pulse 2s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}

  /* ---------- layout ---------- */
  .grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:16px;margin-top:18px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);min-width:0;
    box-shadow:var(--shadow);padding:18px 20px;min-width:0}
  .span-12{grid-column:span 12}.span-8{grid-column:span 8}.span-6{grid-column:span 6}
  .span-4{grid-column:span 4}.span-3{grid-column:span 3}
  .eyebrow{display:flex;align-items:center;gap:8px;margin:0 0 12px;
    font-size:10.5px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:var(--mute)}
  .eyebrow::before{content:"";width:9px;height:9px;border-radius:2px;background:var(--orange);flex:none}
  .eyebrow .count{margin-left:auto;letter-spacing:0;font-weight:600;font-size:11px;color:var(--mute);
    background:var(--card-2);border:1px solid var(--line);border-radius:999px;padding:1px 8px}

  /* ---------- kpi ---------- */
  .kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
  .kpi{background:linear-gradient(180deg,var(--card) 0%,var(--card-2) 100%);border:1px solid var(--line);
    border-radius:14px;padding:14px 16px;min-width:0}
  .kpi .k{font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--mute);font-weight:700}
  .kpi .v{font-size:30px;font-weight:800;letter-spacing:-.03em;line-height:1.15;margin-top:4px;
    font-variant-numeric:tabular-nums}
  .kpi .v small{font-size:13px;font-weight:600;color:var(--mute);letter-spacing:0;margin-left:3px}
  .kpi .s{font-size:11.5px;color:var(--mute);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .kpi.hot .v{color:var(--orange-2)}
  .kpi.good .v{color:var(--green)}

  /* ---------- jobs ---------- */
  .job{display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px dashed var(--line)}
  .job:last-child{border-bottom:0}
  .job .pill{flex:none;font-size:10.5px;font-weight:700;letter-spacing:.04em;padding:3px 9px;border-radius:7px;
    background:var(--orange-soft);color:var(--orange-2);white-space:nowrap}
  .job .cmd{flex:1;min-width:0;font-size:12px;color:var(--ink-2);white-space:nowrap;overflow:hidden;
    text-overflow:ellipsis;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
  .job .t{flex:none;font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums}

  /* ---------- charts ---------- */
  .chart{margin-top:6px}
  .chart .row{display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:2px}
  .chart .name{font-size:12px;color:var(--ink-2);font-weight:600}
  .chart .last{font-size:11.5px;color:var(--mute);font-variant-numeric:tabular-nums}
  .chart svg{width:100%;height:96px;display:block;overflow:visible}
  .chart .axis{font-size:9.5px;fill:var(--mute)}
  .legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:6px;font-size:11.5px;color:var(--mute)}
  .legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:middle}
  .spark{width:100%;height:34px;display:block}

  /* ---------- pipeline ---------- */
  .pipe{display:flex;flex-direction:column;gap:0}
  .pipe .step{position:relative;display:flex;align-items:center;gap:10px;padding:9px 12px;
    border:1px solid var(--line);border-radius:11px;background:var(--card-2);font-size:12.5px}
  .pipe .step b{font-weight:700}
  .pipe .step .st{margin-left:auto;font-size:11px;color:var(--mute)}
  .pipe .step.on{background:#fff8ef;border-color:var(--orange);box-shadow:0 0 0 3px var(--orange-soft)}
  .pipe .step.ok{background:var(--green-soft);border-color:#cadcc0}
  .pipe .arrow{height:14px;display:grid;place-items:center;color:var(--line-2);font-size:12px}
  .progress{height:6px;border-radius:999px;background:#eae0cd;overflow:hidden;margin-top:8px}
  .progress > i{display:block;height:100%;border-radius:999px;background:linear-gradient(90deg,var(--orange),#f0a06f)}
  .pipe .step .mini{flex:0 0 72px;height:4px;border-radius:999px;background:#eae0cd;overflow:hidden}
  .pipe .step .mini i{display:block;height:100%;background:linear-gradient(90deg,var(--orange),#f0a06f)}
  .evalbar{display:flex;align-items:center;gap:10px;margin-top:8px;padding:6px 10px;
    border:1px dashed var(--line-2);border-radius:9px;background:#faf5ea}
  .evalbar .etxt{font-size:11px;color:var(--ink-2);line-height:1.5;white-space:nowrap}
  .evalbar .etxt b{color:var(--green);font-weight:700}
  .evalbar .etxt i{font-style:normal;color:var(--mute);font-size:10px}
  .evalbar .espark{flex:1;height:34px;min-width:60px;display:block}

  /* ---------- tables ---------- */
  .tbl{width:100%;border-collapse:collapse;font-size:12.5px}
  .tbl th{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--mute);
    text-align:left;padding:6px 8px;border-bottom:1px solid var(--line-2);white-space:nowrap}
  .tbl td{padding:8px;border-bottom:1px solid var(--line);vertical-align:middle}
  .tbl tr:last-child td{border-bottom:0}
  .tbl td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
  .tbl td.path{max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--mute);font-size:11.5px}
  .badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;
    background:var(--blue-soft);color:#4f6d84;white-space:nowrap}
  .badge.rank1{background:var(--green-soft);color:#4b6b3c}
  .badge.rank-bad{background:#f6e3d9;color:#a4593d}
  .scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:0 -4px;padding:0 4px}

  /* ---------- logs ---------- */
  pre.log{margin:0;font:11.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--ink-2);
    white-space:pre-wrap;word-break:break-all;max-height:190px;overflow:auto;
    background:var(--card-2);border:1px solid var(--line);border-radius:10px;padding:10px 12px}

  .empty{color:var(--mute);font-size:12.5px;padding:14px;border:1px dashed var(--line-2);border-radius:12px;
    text-align:center;background:rgba(255,255,255,.25)}
  .row2{display:flex;gap:14px;flex-wrap:wrap;align-items:baseline}
  .muted{color:var(--mute)}
  .mt10{margin-top:10px}.mt14{margin-top:14px}
  .runhead{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:4px}
  .runhead b{font-size:12.5px}
  .runhead span{font-size:11px;color:var(--mute)}
  footer{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);color:var(--mute);
    font-size:11.5px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
  .err{background:#f8e3dc;border:1px solid #e7b8a8;color:#8f4232;padding:10px 14px;border-radius:12px;margin-top:14px;display:none}

  /* ---------- mobile ---------- */
  @media (max-width:980px){
    .span-8,.span-6,.span-4,.span-3{grid-column:span 12}
    .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  }
  @media (max-width:600px){
    .wrap{padding:16px 14px 44px}
    .masthead{padding-bottom:14px;gap:12px}
    .wordmark{font-size:17px}
    .chips{justify-content:flex-start}
    .chip{font-size:11px;padding:5px 10px}
    .card{padding:15px 14px;border-radius:15px}
    .kpi .v{font-size:25px}
    .kpi{padding:12px}
    .grid{gap:12px;margin-top:14px}
    .job .cmd{font-size:11px}
    .tbl th:nth-child(5),.tbl td:nth-child(5){display:none}
    .chart svg{height:84px}
    .scroll{margin:0 -6px;padding:0 6px}
  }
  .chip.refresh{cursor:pointer;font:inherit;font-size:12px;color:var(--ink-2);background:var(--card);
    border:1px solid var(--line-2);border-radius:999px;padding:6px 12px}
  .chip.refresh:hover{color:var(--orange-2);border-color:var(--orange)}
  .chip.refresh:active{transform:translateY(1px)}
  .pull{position:fixed;left:0;right:0;top:0;height:0;overflow:hidden;display:grid;place-items:center;
    background:linear-gradient(180deg,var(--orange-soft),rgba(248,226,211,0));color:var(--orange-2);
    font-size:12px;font-weight:700;transition:height .15s;z-index:50}
  .pull.on{height:52px}

  /* ---------- BC hero ---------- */
  .bc-hero{position:relative;overflow:hidden;background:linear-gradient(180deg,#fbf7ee,#f8f0e1);
    border:1px solid var(--line);border-radius:24px;box-shadow:var(--shadow);
    padding:22px 22px 18px;margin:18px 0 20px}
  .bc-hero:before{content:"";position:absolute;left:0;right:0;top:0;height:4px;
    background:linear-gradient(90deg,var(--orange),#e8a06a 55%,transparent)}
  .bc-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
  .bc-title{font-size:26px;font-weight:800;letter-spacing:-.02em;margin-top:6px}
  .bc-live{font-size:11px;font-weight:700;color:var(--orange-2);display:flex;align-items:center;gap:7px;
    background:var(--orange-soft);border-radius:99px;padding:5px 11px;white-space:nowrap}
  .bc-progress{height:10px;background:#ece1cd;border-radius:99px;margin:16px 0 8px;overflow:hidden}
  .bc-progress i{display:block;height:100%;width:0;border-radius:99px;
    background:linear-gradient(90deg,#c95d2b,#e0703a,#e8a06a);transition:width .6s}
  .bc-meta{font-size:12px;color:var(--mute);display:flex;gap:14px;flex-wrap:wrap;margin-bottom:14px}
  .bc-kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px}
  .bc-kpi{background:#fffdf7;border:1px solid var(--line);border-radius:14px;padding:10px 12px;min-width:0;overflow:hidden}
  .bc-kpi .k{font-size:10.5px;letter-spacing:.08em;color:var(--mute);text-transform:uppercase}
  .bc-kpi .v{font-size:clamp(15px,4.2vw,19px);font-weight:800;margin-top:3px;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .bc-kpi .v small{font-size:11px;font-weight:600;color:var(--mute)}
  .bc-kpi .s{font-size:11px;color:var(--mute)}
  .bc-kpi.hot .v{color:var(--orange-2)} .bc-kpi.good .v{color:var(--green)}
  .bc-charts{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
  .bc-chart{background:#fffdf7;border:1px solid var(--line);border-radius:14px;padding:10px 12px;min-width:0}
  .bc-lbl{font-size:11px;color:var(--mute);display:flex;justify-content:space-between;gap:8px}
  .bc-cycles{margin-top:14px}
  @media (max-width:900px){.bc-kpis{grid-template-columns:repeat(3,minmax(0,1fr))}
    .bc-charts{grid-template-columns:1fr}.bc-title{font-size:21px}}
  @media (max-width:560px){.bc-kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
    .bc-hero{padding:18px 14px 14px}.bc-meta{gap:8px 12px}}
</style>
</head>
<body>
<div class="pull" id="pull"><span id="pullText">下拉刷新</span></div>
<div class="wrap">
  <header class="masthead">
    <div class="brand">
      <div class="mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="#f6efe2" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="4" width="18" height="16" rx="3"/><path d="M8 9h8M8 13h5M8 17h7"/>
        </svg>
      </div>
      <div>
        <div class="wordmark">riichi-c<small>TRAINING MONITOR · 只读</small></div>
      </div>
    </div>
    <div class="chips">
      <span class="chip"><i class="dot" id="dot"></i><span id="chipJobs">连接中</span></span>
      <span class="chip" id="chipDisk">磁盘 --</span>
      <span class="chip" id="chipCpu">CPU --</span>
      <span class="chip" id="chipMem">内存 --</span>
      <span class="chip" id="chipTime">--:--:--</span>
      <button class="chip refresh" id="refreshBtn" title="手动刷新">↻ 刷新</button>
    </div>
  </header>

  <div class="err" id="err"></div>

  <section class="bc-hero" id="ppoCard" style="display:none">
    <div class="bc-head">
      <div>
        <div class="eyebrow">在线自对弈 · PPO <span class="count" id="ppoChip">--</span></div>
        <div class="bc-title">策略梯度（KL 锚定 BC）</div>
      </div>
      <div class="bc-live"><i class="dot" id="ppoDot"></i><span id="ppoLiveText">LIVE</span></div>
    </div>
    <div class="bc-progress"><i id="ppoBar"></i></div>
    <div class="bc-meta" id="ppoMeta">--</div>
    <div class="bc-kpis" id="ppoKpis"></div>
    <div class="bc-charts">
      <div class="bc-chart"><div class="bc-lbl"><span>局末奖励（/3000）</span><span id="ppoRewLast"></span></div><div id="ppoRewChart"></div></div>
      <div class="bc-chart"><div class="bc-lbl"><span>与 BC 的 KL</span><span id="ppoKlLast"></span></div><div id="ppoKlChart"></div></div>
    </div>
  </section>

  <section class="bc-hero" id="bcCard" style="display:none">
    <div class="bc-head">
      <div>
        <div class="eyebrow"><span id="bcTitle">天凤 BC · 人类牌谱克隆</span> <span class="count" id="bcChip">--</span></div>
        <div class="bc-title">人类牌谱行为克隆</div>
      </div>
      <div class="bc-live"><i class="dot" id="bcDot"></i><span id="bcLiveText">LIVE</span></div>
    </div>
    <div class="bc-progress"><i id="bcBar"></i></div>
    <div class="bc-meta" id="bcMeta">--</div>
    <div class="bc-kpis" id="bcKpis"></div>
    <div class="bc-charts">
      <div class="bc-chart"><div class="bc-lbl"><span>训练 loss</span><span id="bcLossLast"></span></div><div id="bcLoss"></div></div>
      <div class="bc-chart"><div class="bc-lbl"><span>验证一致率</span><span id="bcAccLast"></span></div><div id="bcAcc"></div></div>
    </div>
    <div class="bc-cycles" id="bcCycles"></div>
  </section>

  <div class="grid">
    <section class="card span-12">
      <div class="eyebrow">总览 <span class="count" id="kpiNow">--</span></div>
      <div class="kpis">
        <div class="kpi hot"><div class="k">Running</div><div class="v" id="kRunning">0</div><div class="s" id="kRunningS">训练进程</div></div>
        <div class="kpi"><div class="k">Round</div><div class="v" id="kRound">--</div><div class="s" id="kRoundS">当前轮次</div></div>
        <div class="kpi good"><div class="k">Best · 1v3</div><div class="v" id="kBest">--</div><div class="s" id="kBestS">平均名次</div></div>
        <div class="kpi"><div class="k">Disk free</div><div class="v" id="kDisk">--<small>G</small></div><div class="s" id="kDiskS">项目盘</div></div>
      </div>
    </section>

    <section class="card span-6">
      <div class="eyebrow">正在运行 <span class="count" id="jobsCount">0</span></div>
      <div id="jobs"></div>
    </section>

    <section class="card span-6">
      <div class="eyebrow">后台轮次 · 流水线 <span class="count" id="roundCount">0</span></div>
      <div id="rounds"></div>
    </section>

    <section class="card span-8">
      <div class="eyebrow">蒸馏曲线 <span class="count">loss · 一致率</span></div>
      <div id="charts"></div>
    </section>

    <section class="card span-4">
      <div class="eyebrow">DAgger 生成 <span class="count" id="genCount">0</span></div>
      <div id="gen"></div>
    </section>

    <section class="card span-12">
      <div class="eyebrow">评测结果 <span class="count">avg_rank · avg_pt</span></div>
      <div class="scroll" id="results"></div>
    </section>

    <section class="card span-12">
      <div class="eyebrow">RL 轮次 <span class="count" id="runCount">0</span></div>
      <div class="scroll" id="runs"></div>
    </section>
  </div>

  <footer><span>riichi-c · libriichi C 迁移环境器</span><span>只读监控 · 手动刷新（点「↻ 刷新」或在顶部下拉）</span></footer>
</div>

<script>
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = n => (n>=1e6? (n/1e6).toFixed(1)+'M' : n>=1000? (n/1000).toFixed(n>=10000?0:1)+'k' : String(n));
const dur = s => s<60? s+'s' : s<3600? Math.floor(s/60)+'m'+(s%60)+'s' : Math.floor(s/3600)+'h'+Math.floor((s%3600)/60)+'m';

function evalSpark(ev){
  if(!ev || ev.length<2) return '';
  const W=560,H=26,P=3;
  const a=ev.map(x=>x.agree);
  let y0=Math.min(...a), y1=Math.max(...a); const pad=(y1-y0||0.001)*.25; y0-=pad; y1+=pad;
  const X=i=>P+i/(ev.length-1)*(W-2*P);
  const Y=v=>H-P-(v-y0)/(y1-y0||1)*(H-2*P);
  const line=a.map((v,i)=>(i?'L':'M')+X(i).toFixed(1)+' '+Y(v).toFixed(1)).join(' ');
  const dots=ev.map((e,i)=>`<circle cx="${X(i).toFixed(1)}" cy="${Y(e.agree).toFixed(1)}" r="1.5" fill="#6f8f5f"/>`).join('');
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="espark" role="img">
    <path d="${line}" fill="none" stroke="#6f8f5f" stroke-width="1.6"/>${dots}</svg>`;
}

function areaChart(points, key, color, minMax=true){
  if(!points.length) return '<div class="empty">暂无数据</div>';
  const W=560,H=96,P=6;
  const xs=points.map(p=>p.step), ys=points.map(p=>p[key]);
  const x0=Math.min(...xs), x1=Math.max(...xs)||x0+1;
  let y0=Math.min(...ys), y1=Math.max(...ys);
  if(minMax){const pad=(y1-y0||1)*.15; y0-=pad; y1+=pad;}
  const X=v=>P+(v-x0)/(x1-x0||1)*(W-2*P);
  const Y=v=>H-P-(v-y0)/(y1-y0||1)*(H-2*P);
  const line=points.map((p,i)=>(i?'L':'M')+X(p.step).toFixed(1)+' '+Y(p[key]).toFixed(1)).join(' ');
  const area=line+` L ${X(xs[xs.length-1]).toFixed(1)} ${H-P} L ${X(xs[0]).toFixed(1)} ${H-P} Z`;
  const last=points[points.length-1];
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img">
    <defs><linearGradient id="g${key}" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0" stop-color="${color}" stop-opacity=".28"/>
      <stop offset="1" stop-color="${color}" stop-opacity=".02"/>
    </linearGradient></defs>
    <path d="${area}" fill="url(#g${key})"/>
    <path d="${line}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"
      vector-effect="non-scaling-stroke"/>
    <circle cx="${X(last.step).toFixed(1)}" cy="${Y(last[key]).toFixed(1)}" r="3.2" fill="${color}"/>
  </svg>`;
}


function renderPPO(p){
  const card = $('#ppoCard');
  if(!p || !p.exists){ if(card) card.style.display='none'; return; }
  card.style.display='block';
  const pts = p.points;
  const last = pts[pts.length-1] || {};
  $('#ppoChip').textContent = p.alive ? `iter ${last.iter||0}` : '已结束';
  if($('#ppoLiveText')) $('#ppoLiveText').textContent = p.alive ? 'LIVE' : '已结束';
  $('#ppoDot').className = 'dot' + (p.alive ? ' pulse' : ' off');
  const budget = p.iters_budget || 0;
  const pct = budget ? Math.min(100, (last.iter||0)/budget*100) : 0;
  $('#ppoBar').style.width = pct.toFixed(1)+'%';
  $('#ppoMeta').innerHTML = `<span>步数 <b>${fmt(last.total||0)}</b></span>` +
    `<span>速度 <b>${last.sps||0}</b>/s</span>` +
    `<span>checkpoint <b>${p.ckpts.length}</b></span>` +
    `<span>${esc(p.mtime)}</span>`;
  $('#ppoKpis').innerHTML = [
    ['entropy', (last.ent||0).toFixed(3), 'BC ≈ 0.73', ''],
    ['KL → BC', (last.kl||0).toFixed(4), '早停阈值 0.05', ''],
    ['v loss', (last.vf||0).toFixed(2), '局末点数 /3000', ''],
    ['reward', (last.rew||0).toFixed(4), '近 iter 均值', 'hot'],
  ].map(([k,v,sub,cls])=>`<div class="bc-kpi ${cls}"><div class="k">${k}</div>
      <div class="v">${v}</div><div class="s">${sub}</div></div>`).join('');
  $('#ppoRewLast').textContent = (last.rew||0).toFixed(4);
  $('#ppoKlLast').textContent = (last.kl||0).toFixed(4);
  $('#ppoRewChart').innerHTML = areaChart(pts.map(x=>({step:x.total||0, rew:x.rew||0})), 'rew', '#b4552d');
  $('#ppoKlChart').innerHTML = areaChart(pts.map(x=>({step:x.total||0, kl:x.kl||0})), 'kl', '#6f8f5f');
}

function renderBC(b){
  const card = $('#bcCard');
  if(!b || !b.exists){ card.style.display='none'; return; }
  card.style.display='block';
  const st = b.state||{}, pts = (b.points||[]).filter(p=>typeof p.loss==='number');
  const evs = (b.evals||[]).filter(p=>typeof p.val_acc==='number');
  const SPG = 647;                       // 实测 400 局凤凰卓：647 样本/局
  const games = st.games||0;
  const budget = b.budget_samples || 294400000;   // total_steps × batch
  const seen = st.samples||0, pct = Math.min(100, seen/budget*100);
  const gamesSeen = Math.round(seen/SPG), gamesPct = games? Math.min(100, gamesSeen/games*100) : pct;
  const last = pts[pts.length-1]||{}, lastEv = evs[evs.length-1]||{};
  const now = Date.now()/1000;
  const remain = Math.max(0, (st.cycle_start||now) + 7200 - now);
  const mm = String(Math.floor(remain/60)).padStart(2,'0'), ss = String(Math.floor(remain%60)).padStart(2,'0');
  const hours = (st.elapsed||0)/3600;
  const epoch = games? seen/(games*SPG) : 0;
  const totalSteps = b.budget_steps || 0;
  const meta = b.meta || {};
  const epochs = Math.max(1, meta.epochs || 1);
  const spe = epochs > 1 && totalSteps ? totalSteps / epochs : Math.max(1, totalSteps);
  const epIdx = Math.min(epochs, Math.floor((st.step||0) / spe) + 1);
  const inEp = spe ? Math.min(1, ((st.step||0) % spe) / spe) : 0;
  if($('#bcTitle')) $('#bcTitle').textContent = epochs > 1
      ? `天凤 BC · 人类牌谱克隆 · 第 ${epIdx}/${epochs} 个 epoch`
      : '天凤 BC · 人类牌谱克隆';
  const spsNow = last.sps || 9000;
  const left = Math.max(0, totalSteps - (st.step||0));
  const etaSec = left * 128 / Math.max(1, spsNow);
  const etaH = Math.floor(etaSec/3600), etaM = Math.floor((etaSec%3600)/60);
  const upd = st.updated ? new Date(st.updated*1000).toTimeString().slice(0,8) : '--';
  const fresh = (Date.now()/1000 - (st.updated||0)) < 600;
  if($('#bcLiveText')) $('#bcLiveText').textContent = fresh ? 'LIVE' : '已停止';
  $('#bcChip').textContent = `${b.name||'bc'} · 第 ${epIdx}/${epochs} 个 epoch · step ${fmt(st.step||0)}`;
  $('#bcBar').style.width = pct.toFixed(2)+'%';
  $('#bcMeta').innerHTML = `<span>样本 ${fmt(seen)} / ${fmt(budget)}（${pct.toFixed(1)}%）</span>
    <span>≈ ${fmt(gamesSeen)} 局 / ${fmt(games)}</span>
    <span>总步数 ${fmt(st.step||0)} / ${fmt(totalSteps)}（${totalSteps?((st.step||0)/totalSteps*100).toFixed(1):'--'}%）</span>
    ${meta.init_step?`<span>起始 step ${fmt(meta.init_step)}（续训自 ${meta.init_ckpt||''}）</span>`:''}
    <span>${left>0?`预计还需 ${etaH}h${String(etaM).padStart(2,'0')}m`:'已到目标步数'}</span>`;
  $('#bcKpis').innerHTML = [
    ['loss', last.loss?last.loss.toFixed(4):'--', `近 50 步 · ${upd}`, 'hot'],
    ['train acc', last.acc?(last.acc*100).toFixed(2)+'%':'--', '近 50 步', ''],
    ['val acc', lastEv.val_acc?(lastEv.val_acc*100).toFixed(2)+'%':'--', `cycle ${lastEv.cycle??'--'} 末`, 'good'],
    ['吞吐', last.sps?fmt(Math.round(last.sps)):'--', 'samples/s · 单卡', ''],
    ['样本进度', pct.toFixed(1)+'%', `${fmt(gamesSeen)} / ${fmt(games)} 局`, ''],
    ['epoch', epoch.toFixed(2), `一 epoch ≈ ${(games*SPG/Math.max(1,last.sps||9000)/3600).toFixed(1)} h`, '']
  ].map(([k,v,sub,cls])=>`<div class="bc-kpi ${cls}"><div class="k">${k}</div>
      <div class="v">${v}</div><div class="s">${sub}</div></div>`).join('');
  $('#bcLoss').innerHTML = pts.length ? areaChart(pts.slice(-240),'loss','#e0703a') : '<div class="empty">等待数据</div>';
  $('#bcAcc').innerHTML = evs.length ? areaChart(evs.slice(-30),'val_acc','#6f8f5f') : '<div class="empty">第一个 cycle 结束后出点</div>';
  $('#bcLossLast').textContent = last.loss ? `${last.loss.toFixed(4)} · lr ${(last.lr||0).toExponential(1)} · ${upd}` : '';
  $('#bcAccLast').textContent = lastEv.val_acc ? `${(lastEv.val_acc*100).toFixed(2)}% · step ${fmt(lastEv.step||0)}` : '';
  $('#bcCycles').innerHTML = evs.length ? `<table class="tbl">
    <tr><th>cycle</th><th class="num">step</th><th class="num">样本</th><th class="num">val loss</th><th class="num">val acc</th></tr>` +
    evs.slice(-6).reverse().map(e=>`<tr><td>${e.cycle??'--'}</td><td class="num">${fmt(e.step||0)}</td>
      <td class="num">${fmt(e.samples||0)}</td><td class="num">${(e.val_loss||0).toFixed(4)}</td>
      <td class="num"><span class="badge rank1">${((e.val_acc||0)*100).toFixed(2)}%</span></td></tr>`).join('')+'</table>' : '';
}

function render(s){
  $('#chipJobs').textContent = s.jobs.length ? `${s.jobs.length} 个任务运行中` : '空闲';
  $('#dot').className = 'dot' + (s.jobs.length ? ' pulse' : ' off');
  $('#chipDisk').textContent = `磁盘 ${s.disk_free_gb}G / ${s.disk_total_gb}G`;
  $('#chipCpu').textContent = s.cpu_pct == null ? `CPU 采样中 · ${s.cpu_cores} 核`
    : `CPU ${s.cpu_pct.toFixed(0)}% · ${s.cpu_cores} 核`;
  $('#chipMem').textContent = `内存 ${s.mem_used_gb} / ${s.mem_total_gb}G`;
  $('#chipTime').textContent = s.now.slice(11);
  $('#kpiNow').textContent = s.now.slice(0,10);

  $('#kRunning').textContent = s.jobs.length;
  $('#kRunningS').textContent = s.jobs.length ? s.jobs.map(j=>j.kind).filter((v,i,a)=>a.indexOf(v)===i).join(' · ') : '没有任务在跑';
  const r = (s.rounds[0]||null);
  $('#kRound').textContent = r ? r.name : '--';
  $('#kRoundS').textContent = r ? (r.done?'已完成':`${r.stage}`) : '暂无轮次';
  const evals = s.results.filter(x=>x.kind==='1v3');
  const best = evals.slice().sort((a,b)=>a.avg_rank-b.avg_rank)[0];
  $('#kBest').textContent = best ? best.avg_rank.toFixed(3) : '--';
  $('#kBestS').textContent = best ? `${best.games} 局 · ${best.mtime}` : '平均名次';
  $('#kDisk').innerHTML = `${s.disk_free_gb}<small>G</small>`;
  $('#kDiskS').textContent = `共 ${s.disk_total_gb}G`;

  try{ renderPPO(s.ppo); }catch(e){ console.error(e); if($('#ppoCard')) $('#ppoCard').style.display='none'; }
  try{ renderBC(s.bc); }catch(e){ console.error(e); $('#bcCard').style.display='none'; }
  // BC 在跑时置顶，PPO 历史卡放后面
  if(s.bc && s.bc.exists){ const bc=$('#bcCard'), ppo=$('#ppoCard');
    if(bc && ppo && ppo.parentNode){ ppo.parentNode.insertBefore(bc, ppo); }
  }

  // jobs
  $('#jobsCount').textContent = s.jobs.length;
  $('#jobs').innerHTML = s.jobs.length ? s.jobs.map(j=>`
    <div class="job"><span class="pill">${esc(j.kind)}</span>
      <span class="cmd" title="${esc(j.cmd)}">${esc(j.cmd)}</span>
      <span class="t">${dur(j.elapsed)}</span></div>`).join('')
    : '<div class="empty">当前没有训练进程 · 后台轮次启动后会出现在这里</div>';

  // rounds pipeline
  $('#roundCount').textContent = s.rounds.length;
  const stages = [['gen','生成'],['merge','合并'],['distill','蒸馏'],['export','导出'],['1v3','评测'],['rh_table','牌桌']];
  $('#rounds').innerHTML = s.rounds.length ? s.rounds.map(r=>{
    const idx = stages.findIndex(x=>x[0]===r.stage);
    const pct = r.distill_total ? Math.min(100, Math.round(r.distill_step/r.distill_total*100)) : 0;
    const games = r.gen_files;
    const genPct = r.gen_total ? Math.min(100, Math.round(games/r.gen_total*100)) : 0;
    const mergePct = r.merge_total ? Math.min(100, Math.round(r.merge_files/r.merge_total*100)) : 0;
    const evalPct = r.eval_total ? Math.min(100, Math.round(r.eval_files/r.eval_total*100)) : 0;
    const rhPct = r.rh_total ? Math.min(100, Math.round(r.rh_files/r.rh_total*100)) : 0;
    const pcts = [genPct, mergePct, pct, 0, evalPct, rhPct];
    const texts = [
      `${Math.min(games, r.gen_total)}/${r.gen_total} 局`,
      r.merge_total ? (r.merge_files >= r.merge_total ? `${r.merge_files} 个` : `${r.merge_files}/${r.merge_total} 个`) : ((r.done||idx>1)?'完成':'—'),
      `${r.distill_step}/${r.distill_total} 步`,
      (r.done||idx>3)?'完成':'—',
      `${r.eval_files}/${r.eval_total} 局`,
      `${r.rh_files}/${r.rh_total} 局`,
    ];
    const items = stages.map((st,i)=>`
      <div class="step ${r.done||(idx>i)?'ok':(idx===i?'on':'')}">
        <b>${st[1]}</b>
        <div class="mini"><i style="width:${(r.done||idx>i)?100:pcts[i]}%"></i></div>
        <span class="st">${texts[i]}</span></div>
      ${i<stages.length-1?'<div class="arrow">↓</div>':''}`).join('');
    const p = r.done ? 100 : (pcts[idx] || 0);
    const lastEv = (r.evals && r.evals.length) ? r.evals[r.evals.length-1] : null;
    const evb = (r.evals && r.evals.length>1) ? `<div class="evalbar">
        <span class="etxt">agree <b>${(lastEv.agree*100).toFixed(1)}%</b> · KL ${lastEv.kl.toFixed(3)}<br><i>${r.evals.length} 个评估点 · step ${fmt(r.evals[0].step)}→${fmt(lastEv.step)}</i></span>
        ${evalSpark(r.evals)}</div>` : '';
    return `<div class="runhead"><b>轮次 ${esc(r.name)}</b><span>${esc(r.mtime)} · ${r.done?'完成':esc(r.stage)}</span></div>
      <div class="progress"><i style="width:${p}%"></i></div>
      <div class="mt10">${items}</div>${evb}` + (r.done?'':'');
  }).join('<hr style="border:0;border-top:1px dashed var(--line);margin:14px 0">')
    : '<div class="empty">还没有后台轮次</div>';

  // charts
  $('#charts').innerHTML = s.distills.length ? s.distills.map(d=>{
    const last = d.points[d.points.length-1] || {};
    const lastEval = d.evals[d.evals.length-1];
    const rr = s.rounds.find(x=>('distill_'+x.name)===d.name);
    const tot = rr ? rr.distill_total : 0;
    const dp = tot && last.step ? Math.min(100, Math.round(last.step/tot*100)) : 0;
    return `<div class="chart">
      <div class="row"><span class="name">${esc(d.name)}</span>
        <span class="last">${last.step?`step ${fmt(last.step)}${tot?` / ${fmt(tot)}`:''} · loss ${last.loss.toFixed(3)} · ${fmt(last.sps)}/s`:''}
        ${lastEval?` · agree ${lastEval.agree.toFixed(4)}`:''}</span></div>
      ${tot?`<div class="progress" style="margin:4px 0 10px"><i style="width:${dp}%"></i></div>`:''}
      ${areaChart(d.points,'loss','#e0703a')}
    </div>`;
  }).join('<hr style="border:0;border-top:1px dashed var(--line);margin:12px 0">')
    : '<div class="empty">暂时没有蒸馏日志</div>';

  // gen
  $('#genCount').textContent = s.gen.length;
  $('#gen').innerHTML = s.gen.length ? `<div class="scroll"><table class="tbl">
    <tr><th>日志</th><th>块</th><th class="num">局数</th><th class="num">局/s</th></tr>` +
    s.gen.map(g=>`<tr><td class="path" title="${esc(g.name)}">${esc(g.name)}</td>
      <td class="num">${g.chunk}</td><td class="num">${g.games}</td>
      <td class="num">${g.games_per_s.toFixed(2)}</td></tr>`).join('')+'</table></div>'
    : '<div class="empty">暂无生成进度</div>';

  // results
  $('#results').innerHTML = s.results.length ? `<table class="tbl">
    <tr><th>类型</th><th>时间</th><th class="num">局数</th><th class="num">avg_rank</th>
      <th class="num">avg_pt</th><th>模型</th><th>结果</th></tr>` +
    s.results.map(r=>{
      const cls = r.avg_rank<=2.1?'rank1':(r.avg_rank>=3?'rank-bad':'');
      return `<tr><td><span class="badge">${esc(r.kind)}</span></td>
        <td class="muted">${esc(r.mtime)}</td><td class="num">${r.games??'—'}</td>
        <td class="num"><span class="badge ${cls}">${r.avg_rank.toFixed(3)}</span></td>
        <td class="num">${r.avg_pt==null?'—':r.avg_pt.toFixed(2)}</td>
        <td class="path" title="${esc(r.student)}">${esc(r.student)}</td>
        <td class="path" title="${esc(r.path)}">${esc(r.path)}</td></tr>`;
    }).join('')+'</table>' : '<div class="empty">暂无评测结果</div>';

  // runs
  $('#runCount').textContent = s.runs.length;
  $('#runs').innerHTML = s.runs.length ? `<table class="tbl">
    <tr><th>run</th><th>更新</th><th>最新指标</th><th style="width:220px">趋势</th></tr>` +
    s.runs.map(x=>{
      const m = x.metrics[x.metrics.length-1]||{};
      const keys = Object.keys(m).filter(k=>k!=='step').slice(0,5);
      const metric = keys.map(k=>`${esc(k)} ${typeof m[k]==='number'? m[k].toFixed(3):m[k]}`).join(' · ');
      const pts = x.metrics.filter(p=>typeof p.loss==='number');
      return `<tr><td><b>${esc(x.name)}</b></td><td class="muted">${esc(x.mtime)}</td>
        <td class="muted" style="font-size:12px">${metric||'—'}</td>
        <td>${pts.length?areaChart(pts,'loss','#7f9aae'):''}</td></tr>`;
    }).join('')+'</table>' : '<div class="empty">runs/ 为空</div>';
}

async function tick(){
  try{
    const r = await fetch('/api/state',{cache:'no-store'});
    if(!r.ok) throw new Error('HTTP '+r.status);
    render(await r.json());
    $('#err').style.display='none';
  }catch(e){
    $('#err').style.display='block';
    $('#err').textContent='连接失败：'+e.message+'（点右上角「↻ 刷新」重试）';
    $('#dot').className='dot off';
  }
}
tick();
$('#refreshBtn').addEventListener('click', ()=>{ tick(); });
// 顶部下拉一次 = 刷新一次；不做任何定时轮询
function showPull(t){ $('#pullText').textContent = t; $('#pull').classList.add('on'); }
function hidePull(){ $('#pull').classList.remove('on'); }
let _touchY = null, _pulling = false;
document.addEventListener('touchstart', e=>{
  if (window.scrollY <= 0) _touchY = e.touches[0].clientY;
}, {passive:true});
document.addEventListener('touchmove', e=>{
  if (_touchY === null) return;
  const dy = e.touches[0].clientY - _touchY;
  if (dy > 70 && !_pulling){ _pulling = true; showPull('松手刷新'); }
  else if (dy <= 70 && _pulling){ _pulling = false; showPull('下拉刷新'); }
}, {passive:true});
document.addEventListener('touchend', ()=>{
  if (_pulling){ _pulling = false; hidePull(); tick(); }
  _touchY = null;
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "riichi-monitor/2.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            self._send(200, json.dumps(state(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        elif url.path == "/api/log":
            q = parse_qs(url.query)
            name = (q.get("name") or [""])[0]
            n = min(int((q.get("n") or ["120"])[0]), 2000)
            path = os.path.realpath(os.path.join(ROOT, name))
            if not path.startswith(os.path.realpath(ROOT) + os.sep) or not os.path.isfile(path):
                self._send(403, b"forbidden", "text/plain")
                return
            lines = _tail_text(path, 2_000_000).splitlines()[-n:]
            self._send(200, "\n".join(lines).encode("utf-8", "replace"), "text/plain; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        self._send(405, b"read-only monitor", "text/plain")

    def do_PUT(self):  # noqa: N802
        self._send(405, b"read-only monitor", "text/plain")

    def log_message(self, fmt, *args):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3081)
    ap.add_argument("--bind", default="0.0.0.0")
    a = ap.parse_args()
    httpd = ThreadingHTTPServer((a.bind, a.port), Handler)
    print(f"monitor on http://{a.bind}:{a.port}  root={ROOT}", flush=True)
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
