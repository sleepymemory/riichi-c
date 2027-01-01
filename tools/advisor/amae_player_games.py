#!/usr/bin/env python3
"""从牌谱屋 (amae-koromo) 列出玩家最近 4 人对局，并逐局抓取官方原始牌谱 JSON。

为什么这样做：
  - 牌谱屋页面直接列出该玩家的对局（房间、名次、4 名玩家、时间、paipu 链接），
    不需要登录；但它的后端 API 需要 CAP token，所以这里直接读取页面 DOM
    （滚动虚拟表格，按 uuid 去重、按时间倒序合并）。
  - 官方牌谱 JSON 需要登录账号通过 WebSocket 拉取；逐局调用本仓库
    `fetch_paipu_edge.py`（9222 小号 Edge）即可。

安全 / 反爬：
  - 只用 9222 小号 Edge（默认 profile C:\\Users\\Guoch\\dsh_edge_prof，账号 121709）；
    不打开默认浏览器、不读取任何账号密码；发现监听进程不是小号 profile 就拒绝。
  - 牌谱屋页面按需开 tab，读完立即关闭；不同请求之间 sleep `--interval` 秒（默认 2.5），
    串行不并发，避免触发牌谱屋 / 雀魂限流。
  - 牌谱与清单属于内部数据：写入 tools/advisor/data/（已 gitignore），权限 600。

用法（仓库根）：
  # 1) 只列最近 100 局（4 人模式），写 manifest
  python3 -u tools/advisor/amae_player_games.py list --player 33336 --count 100
  # 2) 抓 manifest 中前 5 局试水
  python3 -u tools/advisor/amae_player_games.py fetch --limit 5
  # 3) 抓全部（已存在的牌谱会自动跳过）
  python3 -u tools/advisor/amae_player_games.py fetch
  # 4) 一步完成
  python3 -u tools/advisor/amae_player_games.py all --count 100 --limit 5
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.advisor import fetch_paipu_edge as edge  # noqa: E402

DEFAULT_PLAYER = "33336"
DEFAULT_COUNT = 100
AMAE_BASE = "https://amae-koromo.sapk.ch/player/"
DEFAULT_PAIPU_DIR = HERE / "data" / "paipu"
DEFAULT_DATA_DIR = HERE / "data"
# 牌谱屋的 4 人模式 id：502=天(4p)，16=王座，15=王座东；其余为未打过的模式，
# 请求时页面会重定向到默认模式，list_games 会按最终路径判断并跳过。
DEFAULT_MODES = [502, 16, 15, 12, 11, 9, 8]

# 在牌谱屋玩家页执行：等待行渲染、按 uuid 收集所有滚动到的行，输出纯 ASCII JSON。
LIST_JS = r"""
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const need = __NEED__;
  const rows = () => [...document.querySelectorAll('.ReactVirtualized__Table__row')];
  function parseRow(row) {
    const gs = row.querySelectorAll('[role="gridcell"]');
    if (gs.length < 4) return null;
    const links = [...row.querySelectorAll('a[title="View game"]')];
    if (!links.length) return null;
    const players = links.map(a => String(a.textContent || '').replace(/\s+/g, ' ').trim());
    const ai = row.querySelector('a[title="AI review"]');
    let v = null;
    if (ai) {
      const par = ai.parentElement;
      if (par) {
        const vs = [...par.querySelectorAll('a[title="View game"]')];
        if (vs.length) v = vs[vs.length - 1];
      }
      if (!v && ai.previousElementSibling && ai.previousElementSibling.getAttribute('title') === 'View game') {
        v = ai.previousElementSibling;
      }
    }
    if (!v) v = links[0];
    const href = String(v.href || '');
    const m = /[?&]paipu=([0-9]{6}-[0-9a-fA-F-]{27,})/.exec(href);
    if (!m) return null;
    const uuid = m[1].split('_')[0].toLowerCase();
    const target = String(v.textContent || '').replace(/\s+/g, ' ').trim();
    const dateCell = gs[3];
    const dateTxt = ((dateCell && dateCell.getAttribute('title')) || (dateCell && dateCell.textContent) || '').trim();
    const dm = /^(\d{4})\/(\d{1,2})\/(\d{1,2})\s+(\d{1,2}):(\d{2})$/.exec(dateTxt);
    const tsMs = dm ? new Date(+dm[1], +dm[2] - 1, +dm[3], +dm[4], +dm[5], 0).getTime() : null;
    const room = String((gs[0] && (gs[0].getAttribute('title') || gs[0].textContent)) || '').trim();
    const rankTxt = String((gs[1] && gs[1].textContent) || '').trim();
    const full = {'１': 1, '２': 2, '３': 3, '４': 4};
    let rank = full[rankTxt[0]] || full[rankTxt[1]] || null;
    if (rank === null && /^[1-4]$/.test(rankTxt)) rank = +rankTxt;
    return {uuid, href, room, rank, target, players, date: dateTxt, ts_ms: tsMs};
  }
  const map = new Map();
  const collect = () => {
    for (const r of rows()) {
      const o = parseRow(r);
      if (o && !map.has(o.uuid)) map.set(o.uuid, o);
    }
  };
  const t0 = Date.now();
  while (Date.now() - t0 < 90000) {
    collect();
    if (map.size > 0) break;
    await sleep(500);
  }
  if (!map.size) {
    const s0 = JSON.stringify({ok: false, reason: 'no rows after 90s', href: String(location.href), title: String(document.title)});
    return s0.replace(/[^\x00-\x7F]/g, c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
  }
  window.scrollTo(0, 0);
  await sleep(400);
  collect();
  let same = 0;
  for (let step = 0; step < 140 && map.size < need; step++) {
    const before = window.scrollY;
    window.scrollBy(0, 420);
    await sleep(350);
    collect();
    if (window.scrollY === before) { same++; if (same >= 2) break; } else same = 0;
  }
  const mode = String(location.pathname.split('/').filter(Boolean).pop() || '');
  let total = null;
  try {
    const tm = /Recorded matches\s+([0-9,]+)/.exec(document.body.innerText || '');
    if (tm) total = +tm[1].replace(/,/g, '');
  } catch (e) { }
  const arr = [...map.values()].sort((a, b) => (b.ts_ms || 0) - (a.ts_ms || 0));
  const out = {ok: true, href: String(location.href), path: String(location.pathname),
               mode: mode, total: total, count: arr.length, games: arr};
  const s = JSON.stringify(out);
  return s.replace(/[^\x00-\x7F]/g, c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
})()
"""


def default_manifest(player: str = DEFAULT_PLAYER, count: int = DEFAULT_COUNT) -> Path:
    return DEFAULT_DATA_DIR / f"amae_player_{player}_{count}.json"


def merge_games(groups: list[list[dict]], limit: int) -> list[dict]:
    """按 uuid 去重，按 ts_ms 倒序合并（None 排最后），取最近 limit 局。"""
    seen: dict[str, dict] = {}
    for group in groups or []:
        for g in group or []:
            if not isinstance(g, dict):
                continue
            u = str(g.get("uuid") or "").strip().lower()
            if not u or u in seen:
                continue
            item = dict(g)
            item["uuid"] = u
            seen[u] = item

    def key(g: dict):
        ts = g.get("ts_ms")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            return (0, 0.0)
        return (1, float(ts))

    items = sorted(seen.values(), key=key, reverse=True)
    if limit and limit > 0:
        return items[:limit]
    return items


def _open_tab(ps_exe: str, port: int, url: str, timeout: float = 40) -> tuple[str, str]:
    script = (
        "$ErrorActionPreference='Stop'\n"
        "$u = '" + url.replace("'", "''") + "'\n"
        "$r = Invoke-RestMethod -Method Put -Uri ('http://127.0.0.1:" + str(int(port)) +
        "/json/new?' + [uri]::EscapeDataString($u))\n"
        "[pscustomobject]@{id=$r.id; url=$r.url} | ConvertTo-Json -Compress\n"
    )
    enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    r = edge._run_ps(ps_exe, ["-EncodedCommand", enc], timeout=timeout)
    if r["timed_out"]:
        edge.fail("CDP", 2, f"打开 tab 超时（{timeout}s）")
    if r["rc"] != 0:
        edge.fail("CDP", 2, f"打开 tab 失败（rc={r['rc']}）：{edge._tail(r, 300)}")
    try:
        d = edge._parse_json_output(r["stdout"])
    except Exception as e:  # noqa: BLE001
        edge.fail("CDP", 2, f"解析打开 tab 结果失败：{e}；stdout={r['stdout'][:200]!r}")
    tid = str((d or {}).get("id") or "").strip()
    if not tid:
        edge.fail("CDP", 2, f"打开 tab 返回没有 id：{r['stdout'][:200]!r}")
    return tid, str((d or {}).get("url") or "")


def _activate_tab(ps_exe: str, port: int, tab_id: str) -> None:
    cmd = (
        f"try {{ Invoke-RestMethod 'http://127.0.0.1:{int(port)}/json/activate/{tab_id}' "
        "| Out-Null; 'OK' } catch { 'FAIL' }"
    )
    enc = base64.b64encode(cmd.encode("utf-16-le")).decode("ascii")
    try:
        edge._run_ps(ps_exe, ["-EncodedCommand", enc], timeout=20)
    except edge.FetchError as e:
        print(f"WARN activate_tab: {e}", file=sys.stderr)


def _tab_urls(ps_exe: str, port: int, timeout: float = 15) -> list[dict]:
    """读取 /json/list（只用于等待新 tab 导航到目标页）。"""
    cmd = (
        "try { $r = Invoke-RestMethod 'http://127.0.0.1:" + str(int(port)) +
        "/json/list' -ErrorAction Stop; ConvertTo-Json -InputObject @($r) -Depth 4 -Compress } "
        "catch { '[]' }"
    )
    enc = base64.b64encode(cmd.encode("utf-16-le")).decode("ascii")
    r = edge._run_ps(ps_exe, ["-EncodedCommand", enc], timeout=timeout)
    try:
        d = edge._parse_json_output(r["stdout"])
    except Exception:  # noqa: BLE001
        return []
    if isinstance(d, dict):
        d = [d]
    return [x for x in d if isinstance(x, dict)] if isinstance(d, list) else []


def _wait_tab_url(ps_exe: str, port: int, tab_id: str, needle: str, timeout: float = 20.0) -> bool:
    """等待新开的 tab 导航到含 needle 的 URL（避免在 about:blank 上下文里执行 JS）。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        for t in _tab_urls(ps_exe, port):
            if str(t.get("id")) == tab_id and needle in str(t.get("url") or ""):
                return True
        time.sleep(0.4)
    return False


def _eval_tab(ps_exe: str, port: int, tab_id: str, js: str, cdp_tab_ps1: str,
              win_temp_win: str, win_temp_wsl: str, timeout_sec: int = 120):
    name = f"ms_amae_{os.getpid()}_{tab_id[:6]}.js"
    expr_wsl = str(Path(win_temp_wsl) / name)
    expr_win = edge._win_join(win_temp_win, name)
    try:
        Path(expr_wsl).write_text(js, encoding="utf-8")
    except OSError as e:
        edge.fail("IO", 7, f"写临时 JS 失败（{expr_wsl}）：{e}")
    last = ""
    for attempt in range(3):
        if attempt:
            time.sleep(1.5)
        r = edge._run_ps(
            ps_exe,
            ["-File", cdp_tab_ps1, "-Port", str(port), "-TabId", tab_id,
             "-ExprFile", expr_win, "-TimeoutSec", str(timeout_sec), "-Activate"],
            timeout=timeout_sec + 30,
        )
        if r["timed_out"]:
            last = f"超时（{timeout_sec}s）"
            continue
        if r["rc"] != 0:
            last = f"rc={r['rc']}：{edge._tail(r, 300)}"
            continue
        if not r["stdout"].strip():
            last = "stdout 为空（执行上下文可能随页面重载被销毁）"
            continue
        try:
            raw = json.loads(r["stdout"].strip())
        except Exception as e:  # noqa: BLE001
            last = f"解析 JS 结果失败：{e}；stdout={r['stdout'][:200]!r}"
            continue
        val = raw.get("value") if isinstance(raw, dict) else raw
        if isinstance(val, str):
            try:
                return json.loads(val)
            except Exception as e:  # noqa: BLE001
                last = f"JS 返回值不是 JSON：{e}；value={val[:200]!r}"
                continue
        return val
    edge.fail("CDP", 2, f"在 tab 执行 JS 失败（试了 3 次）：{last}")


def list_games(player: str, count: int, modes: list[int], ps_exe: str, port: int,
               cdp_tab_ps1: str, win_temp_win: str, win_temp_wsl: str) -> dict:
    """滚动读取牌谱屋各模式玩家页，返回 manifest dict（不写盘）。"""
    groups: list[list[dict]] = []
    mode_meta: list[dict] = []
    for mode in modes:
        url = f"{AMAE_BASE}{player}/{int(mode)}"
        tid = None
        t0 = time.time()
        try:
            tid, _ = _open_tab(ps_exe, port, url)
            _activate_tab(ps_exe, port, tid)
            if not _wait_tab_url(ps_exe, port, tid, f"/player/{player}/", timeout=20.0):
                edge.fail("CDP", 2, f"新 tab 未在 20s 内导航到玩家页（{url}）")
            time.sleep(0.6)
            js = LIST_JS.replace("__NEED__", str(int(count)))
            data = _eval_tab(ps_exe, port, tid, js, cdp_tab_ps1, win_temp_win, win_temp_wsl,
                             timeout_sec=180)
        finally:
            if tid:
                edge.close_tab(ps_exe, port, tid)
        elapsed = time.time() - t0
        mode_meta.append({"mode": int(mode), "elapsed_s": round(elapsed, 1)})
        if not isinstance(data, dict) or not data.get("ok"):
            reason = (data or {}).get("reason") if isinstance(data, dict) else "bad result"
            print(f"MODE {mode} skipped: {reason} ({elapsed:.1f}s)", flush=True)
            continue
        final_mode = str(data.get("mode") or "")
        if final_mode != str(mode):
            print(f"MODE {mode} skipped (redirected to {final_mode}) ({elapsed:.1f}s)", flush=True)
            continue
        games = [g for g in (data.get("games") or []) if isinstance(g, dict) and g.get("uuid")]
        for g in games:
            g["mode"] = int(mode)
        groups.append(games)
        mode_meta[-1].update({"count": len(games), "total": data.get("total")})
        print(f"MODE {mode} rows={len(games)} total={data.get('total')} ({elapsed:.1f}s)", flush=True)
        if 0 < len(modes) and mode != modes[-1]:
            time.sleep(0.8)  # 轻间隔，避免连续请求牌谱屋
    games = merge_games(groups, count)
    manifest = {
        "source": "amae-koromo.sapk.ch",
        "player_id": str(player),
        "count_requested": int(count),
        "count": len(games),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "modes": mode_meta,
        "games": games,
    }
    return manifest


def load_manifest(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
        d = json.loads(raw)
    except OSError as e:
        edge.fail("IO", 7, f"读 manifest 失败（{path}）：{e}")
    except Exception as e:  # noqa: BLE001
        edge.fail("INPUT", 6, f"manifest 不是有效 JSON（{path}）：{e}")
    if not isinstance(d, dict) or not isinstance(d.get("games"), list):
        edge.fail("INPUT", 6, f"manifest 格式不对（{path}）：缺少 games 列表")
    return d


def fetch_manifest(manifest: dict, out_dir: Path, seconds: int = 45, retries: int = 2,
                   interval: float = 2.5, limit: int = 0, max_consecutive_failures: int = 3,
                   runner=None, sleep=time.sleep, print_fn=print) -> dict:
    """逐局抓取 manifest 中的牌谱；已存在且 >2000 字节的牌谱跳过。返回统计 dict。"""
    if runner is None:
        edge.fail("INPUT", 6, "fetch_manifest 需要 runner")
    games = [g for g in (manifest.get("games") or []) if isinstance(g, dict) and g.get("uuid")]
    if limit and limit > 0:
        games = games[:limit]
    fetched = skipped = failed = 0
    failures: list[str] = []
    aborted = None
    consec = 0
    total_n = len(games)
    for i, g in enumerate(games, 1):
        uuid = str(g["uuid"])
        out = Path(out_dir) / f"{uuid}.json"
        try:
            exists = out.is_file() and out.stat().st_size > 2000
        except OSError:
            exists = False
        if exists:
            skipped += 1
            print_fn(f"SKIP {i}/{total_n} {uuid} exists")
            continue
        ok = False
        rc = None
        last_err = ""
        attempt = 0
        for attempt in range(1, max(1, retries) + 1):
            rc, so, se = runner(uuid, out, seconds)
            if rc == 0:
                ok = True
                break
            tail = (se or so or "").strip().splitlines()
            last_err = tail[-1] if tail else ""
            if rc == 3:
                break
            if attempt < retries:
                sleep(interval * 2)
        if ok:
            fetched += 1
            consec = 0
            print_fn(f"FETCH {i}/{total_n} {uuid} ok attempts={attempt}")
        else:
            failed += 1
            consec += 1
            failures.append(uuid)
            print_fn(f"FAIL {i}/{total_n} {uuid} rc={rc} attempts={attempt}: {last_err[:300]}")
            if rc == 3 or consec >= max(1, max_consecutive_failures):
                aborted = f"consecutive_failures={consec} last_rc={rc}"
                print_fn(f"ABORT {aborted}; 已跳过剩余 {total_n - i} 局")
                break
        if interval > 0 and i < total_n:
            sleep(interval)
    return {"fetched": fetched, "skipped": skipped, "failed": failed,
            "failures": failures, "aborted": aborted}


def _fetch_runner(a, limit_seconds: int):
    base = [sys.executable, "-u", str(HERE / "fetch_paipu_edge.py")]
    extra: list[str] = []
    if getattr(a, "port", 9222) != 9222:
        extra += ["--port", str(a.port)]
    if getattr(a, "ps_exe", ""):
        extra += ["--ps-exe", a.ps_exe]
    if getattr(a, "cdp_ps1", ""):
        extra += ["--cdp-ps1", a.cdp_ps1]
    if getattr(a, "expected_account_id", ""):
        extra += ["--expected-account-id", a.expected_account_id]
    if getattr(a, "expected_profile", ""):
        extra += ["--expected-profile", a.expected_profile]

    def run(uuid: str, out: Path, seconds: int):
        cmd = base + [uuid, "--seconds", str(seconds), "--out", str(out)] + extra
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 150)
            return p.returncode, p.stdout or "", p.stderr or ""
        except subprocess.TimeoutExpired:
            return 124, "", f"fetch_paipu_edge 超时（{seconds + 150}s）"

    return run


def _make_env(a) -> dict:
    win_user = os.environ.get("WIN_USER", "Guoch")
    win_temp_win = os.environ.get("WIN_TEMP", rf"C:\Users\{win_user}\AppData\Local\Temp")
    win_temp_wsl = os.environ.get("WIN_TEMP_WSL", f"/mnt/c/Users/{win_user}/AppData/Local/Temp")
    ps_exe = a.ps_exe or os.environ.get(
        "PS_EXE", "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    expected_profile = (
        a.expected_profile or os.environ.get("EXPECTED_EDGE_PROFILE", rf"C:\Users\{win_user}\dsh_edge_prof")
    ).strip()
    expected_account = (
        a.expected_account_id or os.environ.get(
            "EXPECTED_ALT_ACCOUNT_ID", edge.DEFAULT_EXPECTED_ALT_ACCOUNT_ID)
    ).strip()
    if not expected_profile:
        edge.fail("INPUT", 6, "期望的 Edge profile 路径为空")
    if not expected_account.isdigit():
        edge.fail("INPUT", 6, f"期望账号 ID 不是数字：{expected_account!r}")
    if expected_account == edge.MAIN_ACCOUNT_ID:
        edge.fail("INPUT", 6, f"期望账号不能是主号 {edge.MAIN_ACCOUNT_ID}")
    cdp_tab_ps1 = a.cdp_tab_ps1 or edge._win_join(win_temp_win, "win_cdp_tab.ps1")
    cdp_ps1 = a.cdp_ps1 or edge._win_join(win_temp_win, "win_cdp.ps1")
    edge.ensure_ps1("win_cdp_tab.ps1", cdp_tab_ps1, win_temp_win, win_temp_wsl)
    edge.ensure_ps1("win_cdp.ps1", cdp_ps1, win_temp_win, win_temp_wsl)
    return {
        "win_temp_win": win_temp_win, "win_temp_wsl": win_temp_wsl,
        "ps_exe": ps_exe, "expected_profile": expected_profile,
        "expected_account": expected_account, "cdp_tab_ps1": cdp_tab_ps1, "cdp_ps1": cdp_ps1,
    }


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--player", default=DEFAULT_PLAYER, help="牌谱屋玩家 id（默认 33336）")
    common.add_argument("--count", type=int, default=DEFAULT_COUNT, help="列/抓多少局（默认 100）")
    common.add_argument("--manifest", default="", help="manifest 路径（默认 data/amae_player_<player>_<count>.json）")
    common.add_argument("--port", type=int, default=int(os.environ.get("MAJSOUL_CDP_PORT", "9222")))
    common.add_argument("--ps-exe", default="")
    common.add_argument("--expected-account-id", default="")
    common.add_argument("--expected-profile", default="")
    common.add_argument("--cdp-ps1", default="")
    common.add_argument("--cdp-tab-ps1", default="")

    ap = argparse.ArgumentParser(description="牌谱屋列对局 + 9222 小号 Edge 抓原始牌谱 JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list", parents=[common], help="只列对局写 manifest")
    pl.add_argument("--modes", default=",".join(str(m) for m in DEFAULT_MODES),
                    help="逗号分隔的 4 人模式 id（默认 " + ",".join(str(m) for m in DEFAULT_MODES) + "）")
    pf = sub.add_parser("fetch", parents=[common], help="抓 manifest 里的牌谱 JSON")
    pf.add_argument("--out-dir", default=str(DEFAULT_PAIPU_DIR))
    pf.add_argument("--seconds", type=int, default=45, help="每局抓帧秒数（默认 45）")
    pf.add_argument("--retries", type=int, default=2, help="每局重试次数（默认 2）")
    pf.add_argument("--interval", type=float, default=2.5, help="局间等待秒数（默认 2.5）")
    pf.add_argument("--limit", type=int, default=0, help="只抓前 N 局（0=全部）")
    pf.add_argument("--max-consecutive-failures", type=int, default=3)
    pa = sub.add_parser("all", parents=[common], help="先 list 再 fetch")
    pa.add_argument("--modes", default=",".join(str(m) for m in DEFAULT_MODES))
    pa.add_argument("--out-dir", default=str(DEFAULT_PAIPU_DIR))
    pa.add_argument("--seconds", type=int, default=45)
    pa.add_argument("--retries", type=int, default=2)
    pa.add_argument("--interval", type=float, default=2.5)
    pa.add_argument("--limit", type=int, default=0)
    pa.add_argument("--max-consecutive-failures", type=int, default=3)
    a = ap.parse_args(argv)
    if a.count < 1 or a.count > 200:
        edge.fail("INPUT", 6, "--count 必须在 1..200 之间")
    if a.port < 1 or a.port > 65535:
        edge.fail("INPUT", 6, "--port 不在 1..65535")

    env = _make_env(a)
    manifest_path = Path(a.manifest) if a.manifest else default_manifest(a.player, a.count)
    manifest: dict | None = None

    if a.cmd in ("list", "all"):
        modes = []
        for part in str(a.modes).split(","):
            part = part.strip()
            if not part:
                continue
            if not part.isdigit():
                edge.fail("INPUT", 6, f"--modes 含非法模式 id：{part!r}")
            modes.append(int(part))
        if not modes:
            edge.fail("INPUT", 6, "--modes 为空")
        pid = edge.verify_edge_process(
            edge.check_edge_profile(env["ps_exe"], a.port), env["expected_profile"])
        print(f"EDGE_PROFILE_OK pid={pid} profile={env['expected_profile']}", flush=True)
        manifest = list_games(
            a.player, a.count, modes, env["ps_exe"], a.port,
            env["cdp_tab_ps1"], env["win_temp_win"], env["win_temp_wsl"])
        size = edge.write_atomic_600(manifest_path, manifest)
        print(f"MANIFEST out={manifest_path} games={manifest['count']} bytes={size}", flush=True)
        if not manifest["games"]:
            print("WARN 没有读到任何对局", file=sys.stderr)

    if a.cmd in ("fetch", "all"):
        info = edge.check_account(
            env["ps_exe"], env["cdp_ps1"], a.port, 30, env["win_temp_win"], env["win_temp_wsl"])
        actual = edge.verify_account(info, env["expected_account"])
        print(
            f"ACCOUNT_OK account_id={actual} expected={env['expected_account']} "
            f"visibility={info.get('visibility') or '?'}", flush=True)
        if info.get("visibility") != "visible":
            print("WARN 页面 document.visibilityState 不是 visible；抓帧前请让小号 Edge 可见/前台",
                  file=sys.stderr)
        if manifest is None:
            manifest = load_manifest(manifest_path)
        runner = _fetch_runner(a, a.seconds)
        res = fetch_manifest(
            manifest, Path(a.out_dir), seconds=a.seconds, retries=a.retries,
            interval=a.interval, limit=a.limit,
            max_consecutive_failures=a.max_consecutive_failures, runner=runner)
        print(
            f"DONE fetched={res['fetched']} skipped={res['skipped']} failed={res['failed']} "
            f"aborted={res['aborted']}",
            flush=True,
        )
        if res["aborted"]:
            print(
                "HINT 若 fetch 以 CAPTURE/抓帧 0 帧失败，多半是小号 Edge 登录已过期"
                "（页面错误码 109）；请用户在小号 Edge 手动重新登录后再跑 fetch。",
                file=sys.stderr,
            )
            return 2
        return 0 if res["failed"] == 0 else 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except edge.FetchError as e:
        print(f"ERROR {e.stage}: {e}", file=sys.stderr)
        raise SystemExit(e.code)
