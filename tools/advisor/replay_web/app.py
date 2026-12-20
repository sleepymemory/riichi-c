#!/usr/bin/env python3
"""Serve the replay viewer + 牌谱导入。

用法：
  python3 tools/advisor/replay_web/app.py --port 8765
打开 http://localhost:8765 进入牌谱列表；粘贴对局牌谱链接即可导入分析。
"""
import argparse
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import uuid as uuidlib
from datetime import datetime, timedelta
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.abspath(__file__))
ADVISOR = os.path.dirname(ROOT)
PROJ = os.path.dirname(os.path.dirname(ADVISOR))
sys.path.insert(0, PROJ)
sys.path.insert(0, ADVISOR)

from replay import build  # noqa: E402

DATA = os.path.join(ADVISOR, "data")
PAIPU_DIR = os.path.join(DATA, "paipu")
GAMES_DIR = os.path.join(DATA, "games")
INDEX = os.path.join(GAMES_DIR, "index.json")
os.makedirs(GAMES_DIR, exist_ok=True)

WIN_USER = os.environ.get("WIN_USER", "Guoch")
WIN_TEMP_WIN = os.environ.get(
    "WIN_TEMP", rf"C:\Users\{WIN_USER}\AppData\Local\Temp"
)
WIN_TEMP_WSL = os.environ.get(
    "WIN_TEMP_WSL", f"/mnt/c/Users/{WIN_USER}/AppData/Local/Temp"
)
PS = os.environ.get(
    "PS_EXE", "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
)
WS_PS1 = os.environ.get("WS_PS1", rf"{WIN_TEMP_WIN}\win_ws3.ps1")
WS_OUT = os.environ.get("WS_OUT", rf"{WIN_TEMP_WIN}\ws_import.json")
WS_OUT_WSL = os.environ.get("WS_OUT_WSL", f"{WIN_TEMP_WSL}/ws_import.json")
ME_ACCOUNT_ID = 19421607
ME_NICK = "里的神"

# Mortal 复盘（mjai-reviewer + Mortal 引擎）
VENDOR = os.path.join(ADVISOR, "vendor")
MR_BIN = os.environ.get("MR_BIN", os.path.join(VENDOR, "mjai-reviewer"))
MR_ENGINE = os.environ.get("MR_ENGINE", os.path.join(VENDOR, "student_engine.sh"))
MR_CFG = os.environ.get("MR_CFG", os.path.join(VENDOR, "student_cfg.toml"))
REPORT_DIR = os.path.join(DATA, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_LOCK = threading.Lock()

CACHE = {}
LOCK = threading.Lock()
JOBS = {}


def load_index():
    if not os.path.exists(INDEX):
        return {}
    try:
        return json.loads(open(INDEX, encoding="utf-8").read())
    except Exception:
        return {}


def save_index(idx):
    tmp = INDEX + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)
    os.replace(tmp, INDEX)


def reload_index():
    global INDEX_DATA
    INDEX_DATA = load_index()
    return INDEX_DATA


INDEX_DATA = load_index()


def game_paths(uuid):
    return (os.path.join(PAIPU_DIR, uuid + ".json"),
            os.path.join(PAIPU_DIR, uuid + ".advice.json"))


def report_path(gid, model="student"):
    if model == "mortal":
        return os.path.join(REPORT_DIR, gid + ".mortal.html")
    return os.path.join(REPORT_DIR, gid + ".html")


def build_report(gid, model="student"):
    """生成复盘报告（mjai-reviewer）。model=student 用学生引擎，mortal 用本地 Mortal 模型。"""
    if model not in ("student", "mortal"):
        raise RuntimeError("unknown model: " + str(model))
    idx = load_index()
    meta = idx.get(gid)
    if not meta:
        raise RuntimeError("unknown uuid")
    paipu = os.path.join(PAIPU_DIR, gid + ".json")
    out = report_path(gid, model)
    with REPORT_LOCK:
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(paipu):
            return out
        if not os.path.exists(MR_BIN):
            raise RuntimeError("mjai-reviewer 未安装（tools/advisor/vendor/mjai-reviewer）")
        me = int(meta.get("me") or 0)
        try:
            for a in (json.load(open(paipu, encoding="utf-8")).get("head", {}).get("accounts") or []):
                if int(a.get("account_id") or 0) == ME_ACCOUNT_ID and isinstance(a.get("seat"), int):
                    me = int(a["seat"])
        except Exception:
            pass
        tenhou = os.path.join(REPORT_DIR, gid + ".tenhou.json")
        subprocess.run([sys.executable, "-m", "tools.advisor.p2tenhou", paipu,
                        "--me", str(me), "-o", tenhou],
                       cwd=PROJ, check=True, capture_output=True, timeout=120)
        if model == "mortal":
            subprocess.run([MR_BIN, "-e", "mortal", "-i", tenhou, "-a", str(me),
                            "-o", out, "--mortal-exe", os.path.join(VENDOR, "mortal_review.sh"),
                            "--mortal-cfg", os.path.join(VENDOR, "mortal_cfg.toml"),
                            "--no-open"],
                           check=True, capture_output=True, timeout=1200)
        else:
            try:
                subprocess.run([MR_BIN, "-e", "mortal", "-i", tenhou, "-a", str(me),
                                "-o", out, "--mortal-exe", MR_ENGINE, "--mortal-cfg", MR_CFG,
                                "--no-open"],
                               check=True, capture_output=True, timeout=600)
            except subprocess.CalledProcessError:
                # 学生引擎在少数状态（赤五/杠/和牌推演）仍会与日志不一致，失败时退回 Mortal
                subprocess.run([MR_BIN, "-e", "mortal", "-i", tenhou, "-a", str(me),
                                "-o", out, "--mortal-exe", os.path.join(VENDOR, "mortal_review.sh"),
                                "--mortal-cfg", os.path.join(VENDOR, "mortal_cfg.toml"),
                                "--no-open"],
                               check=True, capture_output=True, timeout=900)
        return out


def build_game(uuid):
    if uuid in CACHE:
        return CACHE[uuid]
    paipu, adv = game_paths(uuid)
    meta = INDEX_DATA.get(uuid, {})
    if not os.path.exists(paipu):
        raise FileNotFoundError(uuid)
    advice = json.load(open(adv, encoding="utf-8")) if os.path.exists(adv) else None
    g = build(paipu, int(meta.get("me", 0)), advice)
    g["meta"]["uuid"] = uuid
    CACHE[uuid] = g
    return g


def title_of(meta):
    players = meta.get("players") or []
    names = " / ".join(p.get("name", "?") for p in players)
    return names or meta.get("uuid", "")


def import_game(url, job):
    try:
        reload_index()
        m = re.search(r"paipu=([0-9]+-[0-9a-fA-F-]{20,})", url or "")
        if not m:
            raise ValueError("URL 里没找到 paipu=<uuid>")
        uuid = m.group(1)
        job["uuid"] = uuid
        if uuid in load_index():
            job.update(state="done", msg="已在列表中")
            return
        job.update(state="fetching", msg="用 9222 小号 Edge 抓包（约 40-60s）…")
        # 清掉上一次抓包的残留，避免脚本失败时把旧牌谱当新牌谱解码
        try:
            if os.path.exists(WS_OUT_WSL):
                os.remove(WS_OUT_WSL)
        except OSError:
            pass
        r = subprocess.run(
            [PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", WS_PS1,
             "-Url", url, "-Seconds", "55", "-Out", WS_OUT],
            capture_output=True, text=True, timeout=150)
        tail = (r.stdout or "").strip().splitlines()[-3:]
        if r.returncode != 0:
            raise RuntimeError("抓包脚本失败：" + ((r.stderr or r.stdout or "")[-400:] or " | ".join(tail)))
        if not os.path.exists(WS_OUT_WSL) or os.path.getsize(WS_OUT_WSL) < 1000:
            raise RuntimeError("抓包失败：" + " | ".join(tail))
        job.update(state="decoding", msg="解码牌谱…")
        paipu, adv = game_paths(uuid)
        r = subprocess.run([sys.executable, os.path.join(ADVISOR, "paipu_ws.py"), WS_OUT_WSL,
                            "--out", paipu],
                           capture_output=True, text=True, timeout=180, cwd=PROJ)
        if r.returncode != 0 or not os.path.exists(paipu):
            raise RuntimeError("解码失败：" + (r.stderr or r.stdout)[-400:])
        doc = json.load(open(paipu, encoding="utf-8"))
        got_uuid = (doc.get("head") or {}).get("uuid")
        if got_uuid != uuid:
            os.remove(paipu)
            raise RuntimeError("抓到的牌谱 uuid 不匹配：请求 %s，实际 %s" % (uuid, got_uuid))
        accounts = (doc.get("head") or {}).get("accounts") or []
        me = None
        seen_self = False
        for a in accounts:
            if a.get("account_id") == ME_ACCOUNT_ID:
                seen_self = True
                me = a.get("seat")
        if me is None:
            for a in accounts:
                if a.get("nickname") == ME_NICK:
                    seen_self = True
                    me = a.get("seat")
        if me is None and seen_self:
            # 对局「自己的牌谱」：自己的 seat 为 None，视角座位是 0
            me = 0
        if me is None:
            raise RuntimeError("牌谱里找不到「里的神」/19421607")
        job.update(state="advice", msg="跑模型建议（约 20-40s）…")
        r = subprocess.run([sys.executable, "-m", "tools.advisor.advice", paipu,
                            "--me", str(me), "--out", adv],
                           capture_output=True, text=True, timeout=300, cwd=PROJ)
        if r.returncode != 0:
            raise RuntimeError("建议计算失败：" + (r.stderr or r.stdout)[-400:])
        stats = {}
        try:
            stats = json.load(open(adv, encoding="utf-8")).get("stats", {})
        except Exception:
            pass
        job.update(state="building", msg="生成回放…")
        g = build(paipu, int(me), json.load(open(adv, encoding="utf-8")))
        meta = {
            "uuid": uuid,
            "me": int(me),
            "imported_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "players": g["meta"]["players"],
            "steps": len(g["steps"]),
            "stats": stats,
            "title": title_of({"players": g["meta"]["players"]}),
        }
        with LOCK:
            idx = load_index()
            idx[uuid] = meta
            save_index(idx)
            reload_index()
        CACHE[uuid] = g
        job.update(state="done", msg="完成", stats=stats)
    except Exception as e:  # noqa: BLE001
        job.update(state="error", msg=str(e)[:500])


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def end_headers(self):
        # 静态页/脚本不缓存，改完刷新即可生效
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self.send_response(302)
            self.send_header("Location", "/games.html")
            self.end_headers()
            return
        if u.path in ("/play.html", "/play"):
            self.send_response(302)
            self.send_header("Location", "/index.html" + (("?" + u.query) if u.query else ""))
            self.end_headers()
            return
        if u.path == "/api/games":
            idx = load_index()
            rows = sorted(idx.values(), key=lambda m: m.get("imported_at", ""), reverse=True)
            self._json(rows)
            return
        if u.path == "/api/analysis":
            q = parse_qs(u.query)
            date = (q.get("date") or [""])[0].strip()
            if not date:
                date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
                self._json({"error": "date must be YYYY-MM-DD"}, 400)
                return
            try:
                day = datetime.strptime(date, "%Y-%m-%d")
            except ValueError:
                self._json({"error": "invalid date"}, 400)
                return
            p = os.path.join(GAMES_DIR, "analysis_" + day.strftime("%y%m%d") + ".json")
            if not os.path.exists(p):
                self._json({"error": "还没有 " + date + " 的分析数据，请先生成 advice 和 analysis 文件"}, 404)
                return
            try:
                with open(p, encoding="utf-8") as f:
                    self._json(json.load(f))
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
            return
        if u.path == "/api/game":
            q = parse_qs(u.query)
            gid = (q.get("uuid") or [""])[0]
            if not gid or gid not in INDEX_DATA:
                self._json({"error": "unknown uuid"}, 404)
                return
            try:
                self._json(build_game(gid))
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
            return
        if u.path == "/report":
            q = parse_qs(u.query)
            gid = (q.get("uuid") or [""])[0]
            model = (q.get("model") or ["student"])[0]
            try:
                p = build_report(gid, model)
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
                return
            data = open(p, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if u.path == "/api/report":
            q = parse_qs(u.query)
            gid = (q.get("uuid") or [""])[0]
            model = (q.get("model") or ["student"])[0]
            self._json({"exists": os.path.exists(report_path(gid, model)) if gid else False})
            return
        if u.path == "/api/import/status":
            q = parse_qs(u.query)
            jid = (q.get("id") or [""])[0]
            self._json(JOBS.get(jid, {"state": "unknown"}))
            return
        super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/import":
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            url = (body.get("url") or "").strip()
            if not url:
                self._json({"error": "url required"}, 400)
                return
            jid = uuidlib.uuid4().hex[:10]
            job = {"state": "queued", "msg": "", "url": url, "stats": {}}
            JOBS[jid] = job
            threading.Thread(target=import_game, args=(url, job), daemon=True).start()
            self._json({"id": jid})
            return
        self.send_error(404)

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    srv = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}  games={len(INDEX_DATA)}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
