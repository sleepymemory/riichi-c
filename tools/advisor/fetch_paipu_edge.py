#!/usr/bin/env python3
"""通过已登录小号 Edge 的调试端口 9222 抓官方雀魂牌谱（原始 JSON）。

为什么这样做：
  - 官方分享链接只有牌谱 UUID，直接 HTTP 取 JSON 不可行；由已登录账号的浏览器
    页面自己请求牌谱，再抓页面的 WebSocket 帧，可以拿到带动作时间戳的原始格式，
    能直接喂 `compare_live`。
  - 只使用专用小号 Edge（profile `dsh_edge_prof`，默认 9222）已登录的页面；
    本脚本不读取、不打印、不写入任何账号密码，也不读取 Windows 凭据。
  - 账号校验用两条本机证据（当前 Web 客户端 v0.16.304.W.4.0.52 没有
    `GameMgr`/`app`/`NetAgent` 全局变量，只有 `unityInstance`，不能靠它们）：
      1) 9222 的监听进程命令行必须带
         `--user-data-dir=C:\\Users\\Guoch\\dsh_edge_prof`（证明不是默认主浏览器）；
      2) 页面 `localStorage.webgl_crash_user_v1` 必须是预期小号（默认 121709）。
    任一不满足就拒绝；主号 19421607 永远拒绝，绝不作 fallback。
  - Edge 必须是有界面模式，窗口可见/前台，并带防遮挡/防节流 flags；窗口被遮挡时
    `document.visibilityState=hidden`，Unity 会 heartbeat timeout。
  - win_ws3.ps1 优先复用已经打开的 `game.maj-soul.com` 标签页并导航到牌谱页；同一
    profile 已有游戏大厅页时不再新开第二个游戏 tab（新 tab 常卡在 Unity「登入中」、
    抓不到 WebSocket）。只有不存在游戏标签页时才新建。
  - 抓完只关闭**新建**的 tab（`/json/close/<id>`）；复用的标签页保持打开（它可能
    就是大厅页，误关可能是最后一个 tab 导致整个 Edge 退出）。

依赖：Windows PowerShell 5.1 + 已登录小号的 Edge（启动参数 --remote-debugging-port=9222，
`--user-data-dir=C:\\Users\\Guoch\\dsh_edge_prof`，有界面模式），以及本仓库的
`win_cdp.ps1`、`win_ws3.ps1`、`paipu_ws.py` 和 `proto/protocol_pb2.py`（proto 来源见
`proto/README.md`）。WSL 无法直连 127.0.0.1:9222，所以 CDP 操作全部经由 Windows PowerShell 执行。

在仓库根执行（PowerShell 脚本会从仓库自动补拷到 Windows Temp，缺失才拷贝）：

  # 1) 先只检查：9222 是否有已登录小号的雀魂页面
  /home/process/repo/Mortal/miniconda3/bin/python3 -u tools/advisor/fetch_paipu_edge.py --check

  # 2) 下载（位置参数可传完整分享 URL，也可只传 UUID）
  /home/process/repo/Mortal/miniconda3/bin/python3 -u tools/advisor/fetch_paipu_edge.py \
      'https://game.maj-soul.com/1/?paipu=261220-6e403e1f-efe7-402a-96e2-5273c9e6dd33_a220048440'

  # 3) 离线解码已有帧 JSON（不访问 9222，用于排障/测试）
  ... fetch_paipu_edge.py --frames-json /mnt/c/.../ws.json --out /tmp/test.json

成功输出：`SAVED uuid=<uuid> actions=<n> bytes=<n> out=<wsl path>`；
默认输出 `tools/advisor/data/paipu/<uuid>.json`（原子写、权限 600，已被 gitignore）。
失败：stderr 以 `ERROR <STAGE>:` 开头，退出码 2=CDP/PS，3=账号/页面，4=抓帧，
5=解码，6=输入，7=IO。可加 `--keep-frames` 保留临时帧文件（含牌谱内部数据，勿提交）。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.advisor.paipu_ws import decode_frame  # noqa: E402

DEFAULT_OUT_DIR = HERE / "data" / "paipu"
MAIN_ACCOUNT_ID = "19421607"
DEFAULT_EXPECTED_ALT_ACCOUNT_ID = "121709"

UUID_RE = re.compile(
    r"^\d{6}-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

# 此表达式只在已打开的游戏页面执行；输出纯 ASCII 的 JSON 字符串，避免控制台编码问题。
# 当前 Web 客户端 (v0.16.304.W.4.0.52) 没有 GameMgr/app/NetAgent 全局变量（只有
# unityInstance），所以账号证据取 localStorage.webgl_crash_user_v1（实测小号=121709）。
ACCOUNT_CHECK_JS = r"""
(function () {
  var out = {
    ok: false,
    href: String(location.href),
    visibility: String(document.visibilityState || ""),
    source: "localStorage.webgl_crash_user_v1"
  };
  try {
    var v = null;
    if (window.localStorage) {
      v = window.localStorage.getItem("webgl_crash_user_v1");
    }
    if (v === null || v === undefined || String(v).trim() === "") {
      out.reason = "localStorage.webgl_crash_user_v1 missing";
    } else {
      v = String(v).trim();
      if (!/^[0-9]+$/.test(v)) {
        out.reason = "localStorage.webgl_crash_user_v1 invalid";
      } else {
        out.account_id = v;
        out.ok = true;
      }
    }
  } catch (e) {
    out.reason = "exception: " + String(e).slice(0, 120);
  }
  return JSON.stringify(out);
})()
"""

# 读取 9222 监听进程的 PID/名称/命令行。输出 JSON 对象或数组。
# 避免用 $pid（PowerShell 自动变量只读）作循环变量；命名 $procId。
EDGE_PROFILE_PS = r"""
$ErrorActionPreference = "SilentlyContinue"
$port = __PORT__
$owners = @()
try {
  $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction Stop
  foreach ($c in $conns) { if ($c.OwningProcess) { $owners += [int]$c.OwningProcess } }
} catch { }
if ($owners.Count -eq 0) {
  try {
    $lines = netstat -ano | Select-String -Pattern (":" + $port + "\s") | Select-String -Pattern "LISTENING"
    foreach ($l in $lines) {
      $parts = @($l.ToString().Trim() -split "\s+")
      if ($parts.Count -ge 5) { $owners += [int]$parts[$parts.Count - 1] }
    }
  } catch { }
}
$owners = @($owners | Select-Object -Unique)
if ($owners.Count -eq 0) {
  Write-Output '{"ok":false,"reason":"no_listener"}'
  exit 0
}
$result = @()
foreach ($procId in $owners) {
  $p = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $procId) | Select-Object -First 1
  if ($p) {
    $result += [pscustomobject]@{
      pid = [int]$p.ProcessId
      name = [string]$p.Name
      cmdline = [string]$p.CommandLine
    }
  }
}
if ($result.Count -eq 0) {
  Write-Output '{"ok":false,"reason":"no_process"}'
  exit 0
}
ConvertTo-Json -InputObject $result -Depth 4 -Compress
"""


class FetchError(Exception):
    def __init__(self, stage: str, code: int, message: str):
        super().__init__(message)
        self.stage = stage
        self.code = code


def fail(stage: str, code: int, message: str) -> None:
    raise FetchError(stage, code, message)


def normalize_uuid(text: str) -> str:
    """接受裸 UUID 或官方分享 URL，返回小写标准 UUID。"""
    value = (text or "").strip().strip("'\"")
    if not value:
        fail("INPUT", 6, "需要牌谱 UUID 或官方分享 URL")
    if "paipu=" in value:
        value = value.split("paipu=", 1)[1]
        value = re.split(r"[&#\s]", value, maxsplit=1)[0]
    # 分享链接常带 _a220048440 之类的标记；UUID 本身不含下划线。
    value = value.split("_", 1)[0]
    if not UUID_RE.match(value):
        fail(
            "INPUT", 6,
            "UUID 格式不对（应为 YYMMDD-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx）；"
            "分享链接只取 paipu= 到 _ / & / # 之前的部分",
        )
    return value.lower()


def _win_join(base: str, name: str) -> str:
    return base.rstrip("\\/") + "\\" + name


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _run_ps(ps_exe: str, ps_args: list[str], timeout: float) -> dict:
    """运行 PowerShell；超时也返回已产生的 stdout（便于解析 tab=...）。"""
    cmd = [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", *ps_args]
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
        return {
            "rc": p.returncode, "stdout": p.stdout or "",
            "stderr": p.stderr or "", "timed_out": False,
        }
    except FileNotFoundError:
        fail("PS", 2, f"找不到 PowerShell：{ps_exe}（检查 PS_EXE 或 WSL 是否开启 Windows 互操作）")
    except subprocess.TimeoutExpired as e:
        return {
            "rc": None, "stdout": _text(e.stdout), "stderr": _text(e.stderr),
            "timed_out": True,
        }


def _parse_json_output(text: str):
    s = text.strip()
    if not s:
        raise ValueError("stdout 为空")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            return json.loads(s[i:j + 1])
        raise


def _tail(r: dict, limit: int = 700) -> str:
    txt = (r.get("stderr") or r.get("stdout") or "").strip()
    return txt[-limit:]


def ensure_ps1(repo_name: str, win_path: str, win_temp_win: str, win_temp_wsl: str) -> None:
    """Windows Temp 中的默认副本缺失/过期时，从仓库同名脚本补拷。

    只有使用默认 `%TEMP%\\<name>` 路径时才接管；显式 `--ws-ps1/--cdp-ps1` 或环境变量
    指到别处时保持原样。仓库是权威来源，避免 Temp 里残留旧版本。
    """
    default_win = _win_join(win_temp_win, repo_name)
    if win_path != default_win:
        return
    src = HERE / repo_name
    if not src.is_file():
        return
    try:
        data = src.read_bytes()
        dst = Path(win_temp_wsl) / repo_name
        if dst.is_file() and dst.read_bytes() == data:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    except OSError:
        pass  # 让 PowerShell 自己报缺失/权限错误


def _norm_profile(path: str) -> str:
    return (path or "").strip().strip('"').replace("/", "\\").rstrip("\\").lower()


def _cmdline_profile(cmdline: str) -> str:
    m = re.search(r'--user-data-dir=(?:"([^"]+)"|(\S+))', cmdline or "", re.I)
    if not m:
        return ""
    return (m.group(1) or m.group(2) or "").strip()


def check_edge_profile(ps_exe: str, port: int, timeout: float = 25) -> list[dict]:
    """查询 9222 监听进程的 PID/名称/命令行（只读，经 Windows PowerShell）。"""
    script = EDGE_PROFILE_PS.replace("__PORT__", str(int(port)))
    enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    r = _run_ps(ps_exe, ["-EncodedCommand", enc], timeout=timeout)
    if r["timed_out"]:
        fail("CDP", 2, f"检查 {port} 监听进程超时（{timeout}s）")
    if r["rc"] != 0:
        fail("CDP", 2, f"检查 {port} 监听进程失败（rc={r['rc']}）：{_tail(r)}")
    try:
        data = _parse_json_output(r["stdout"])
    except Exception as e:  # noqa: BLE001
        fail("CDP", 2, f"解析 {port} 监听进程结果失败：{e}；stdout={r['stdout'][:300]!r}")
    items = data if isinstance(data, list) else [data]
    if not items:
        fail("CDP", 2, f"{port} 上没有可检查的 Edge 进程")
    if len(items) == 1 and isinstance(items[0], dict) and items[0].get("ok") is False:
        reason = items[0].get("reason") or "unknown"
        if reason in ("no_listener", "no_process"):
            fail(
                "CDP", 2,
                f"{port} 没有监听进程（{reason}）；确认小号 Edge 已启动并带 "
                f"--remote-debugging-port={port}",
            )
        fail("CDP", 2, f"检查 {port} 监听进程失败：{reason}")
    out = [x for x in items if isinstance(x, dict)]
    if not out:
        fail("CDP", 2, f"检查 {port} 监听进程返回空结果")
    return out


def verify_edge_process(infos: list[dict], expected_profile: str) -> int:
    """确认 9222 的监听进程是使用小号 profile 的 msedge.exe。"""
    want = _norm_profile(expected_profile)
    if not want:
        fail("INPUT", 6, "期望的 Edge profile 路径为空")
    seen = []
    for info in infos or []:
        pid = int(info.get("pid") or 0)
        name = str(info.get("name") or "")
        actual = _cmdline_profile(str(info.get("cmdline") or ""))
        seen.append(f"pid={pid} name={name or '?'} profile={actual or '(none)'}")
        if name and name.lower() != "msedge.exe":
            continue
        if _norm_profile(actual) == want:
            return pid
    fail(
        "ACCOUNT", 3,
        f"{' / '.join(seen) if seen else '无进程'}；9222 监听进程不是带小号 profile "
        f"{expected_profile} 的 msedge.exe（可能连到了默认主浏览器）；拒绝使用",
    )


def check_account(ps_exe: str, cdp_ps1: str, port: int, timeout_sec: int,
                  win_temp_win: str, win_temp_wsl: str) -> dict:
    """在 9222 的 game 页读取 localStorage 账号证据；返回解析后的 JSON dict。"""
    name = f"ms_check_account_{os.getpid()}.js"
    expr_wsl = str(Path(win_temp_wsl) / name)
    expr_win = _win_join(win_temp_win, name)
    try:
        Path(expr_wsl).write_text(ACCOUNT_CHECK_JS, encoding="utf-8")
    except OSError as e:
        fail("IO", 7, f"写临时 JS 失败（{expr_wsl}）：{e}")
    try:
        r = _run_ps(
            ps_exe,
            ["-File", cdp_ps1, "-Port", str(port), "-ExprFile", expr_win,
             "-TimeoutSec", str(timeout_sec)],
            timeout=timeout_sec + 20,
        )
    finally:
        try:
            Path(expr_wsl).unlink()
        except OSError:
            pass

    if r["timed_out"]:
        fail("CDP", 2, f"CDP 账号检查超时（{timeout_sec}s）；确认 9222 Edge 是否响应、页面是否在加载")
    if r["rc"] != 0:
        detail = _tail(r)
        if "no page matching" in detail:
            fail(
                "CDP", 2,
                f"9222 上找不到 game.maj-soul.com 页面（{detail}）；"
                "请先打开已登录小号的 Edge 雀魂页面",
            )
        fail("CDP", 2, f"win_cdp.ps1 失败（rc={r['rc']}）：{detail}")
    try:
        remote = _parse_json_output(r["stdout"])
        if not isinstance(remote, dict):
            raise ValueError(f"unexpected RemoteObject: {remote!r}")
        if remote.get("type") == "undefined":
            fail("ACCOUNT", 3, "页面表达式返回 undefined（游戏脚本可能还没加载）")
        val = remote.get("value")
        if isinstance(val, str):
            data = json.loads(val)
        elif isinstance(val, dict):
            data = val
        else:
            desc = remote.get("description") or remote.get("type")
            fail("ACCOUNT", 3, f"页面表达式没有返回 JSON 字符串：{desc}")
    except FetchError:
        raise
    except Exception as e:  # noqa: BLE001
        fail("ACCOUNT", 3, f"解析账号检查结果失败：{e}；stdout={r['stdout'][:300]!r}")
    if not isinstance(data, dict):
        fail("ACCOUNT", 3, f"账号检查结果不是对象：{data!r}")
    return data


def verify_account(info: dict, expected: str) -> str:
    href = str(info.get("href") or "")
    if "game.maj-soul.com" not in href:
        fail("ACCOUNT", 3, f"当前页面不是雀魂：{href}；拒绝继续")
    if not info.get("ok"):
        reason = info.get("reason") or "unknown"
        vis = info.get("visibility") or ""
        fail(
            "ACCOUNT", 3,
            f"雀魂页面未就绪：{reason}（href={href}, visibility={vis}）；"
            "等游戏加载出 localStorage.webgl_crash_user_v1（应为小号 121709）后再试",
        )
    actual = str(info.get("account_id") or "").strip()
    if actual.endswith(".0"):
        actual = actual[:-2]
    if not actual:
        fail("ACCOUNT", 3, "localStorage.webgl_crash_user_v1 为空")
    if actual == MAIN_ACCOUNT_ID:
        fail(
            "ACCOUNT", 3,
            f"9222 当前 localStorage 显示主号 {MAIN_ACCOUNT_ID}，拒绝使用；请换成小号 Edge profile",
        )
    if actual != expected:
        fail(
            "ACCOUNT", 3,
            f"账号不符：期望小号 {expected}（localStorage.webgl_crash_user_v1），"
            f"9222 当前为 {actual}；确认 Edge 使用的是 dsh_edge_prof 小号 profile",
        )
    return actual


def _parse_tab_info(stdout: str) -> tuple[str | None, bool]:
    """解析 win_ws3.ps1 的 `tab=<id> mode=reuse|new <url>` 行。

    返回 (tab_id, reused)。旧版脚本没有 mode= 字段且总是新建 tab，按新建处理。
    """
    m = re.search(r"(?m)^tab=([0-9A-Fa-f]+)\b([^\r\n]*)", stdout or "")
    if not m:
        return None, False
    mode = re.search(r"\bmode=(reuse|new)\b", m.group(2) or "")
    return m.group(1), bool(mode and mode.group(1) == "reuse")


def _parse_tab_id(stdout: str) -> str | None:
    return _parse_tab_info(stdout)[0]


def close_tab(ps_exe: str, port: int, tab_id: str) -> None:
    """通过 Windows PowerShell 调用 /json/close/<id>；失败只告警。"""
    if not tab_id or not re.fullmatch(r"[0-9A-Fa-f]+", tab_id):
        return
    cmd = (
        f"try {{ Invoke-RestMethod -Uri 'http://127.0.0.1:{int(port)}/json/close/{tab_id}' "
        "-ErrorAction Stop | Out-Null; 'CLOSED' } "
        "catch { 'CLOSE_FAILED ' + $_.Exception.Message }"
    )
    enc = base64.b64encode(cmd.encode("utf-16-le")).decode("ascii")
    try:
        r = _run_ps(ps_exe, ["-EncodedCommand", enc], timeout=20)
    except FetchError as e:
        print(f"WARN close_tab: {e}", file=sys.stderr)
        return
    if r["timed_out"]:
        print(f"WARN close_tab: 超时（tab={tab_id}）", file=sys.stderr)
    elif r["rc"] != 0:
        print(f"WARN close_tab: rc={r['rc']} {_tail(r, 200)}", file=sys.stderr)


def capture_frames(ps_exe: str, ws_ps1: str, port: int, url: str, seconds: int,
                   frames_win: str, frames_wsl: str,
                   state: dict | None = None) -> tuple[list[dict], str | None]:
    """调用 win_ws3.ps1 导航（优先复用已有 game 标签页，没有才新建）并抓 WebSocket 帧。

    返回 (frames, tab_id)。state 会记录 tab_id 与 tab_reused（失败/超时也记录已输出的
    部分），调用方据此决定是否关闭 tab：只有新建的 tab 才 close_tab；复用的标签页
    可能是游戏大厅/牌谱页，不能误关。
    """
    r = _run_ps(
        ps_exe,
        ["-File", ws_ps1, "-Port", str(port), "-Url", url,
         "-Seconds", str(seconds), "-Out", frames_win],
        timeout=seconds + 60,
    )
    tab_id, reused = _parse_tab_info(r["stdout"])
    if state is not None:
        if tab_id:
            state["tab_id"] = tab_id
        state["tab_reused"] = bool(tab_id and reused)
    if r["timed_out"]:
        if tab_id and reused:
            detail = f"复用的已有标签页 {tab_id} 不会关闭（可能仍停在牌谱页/加载中）"
        elif tab_id:
            detail = f"已请求关闭新建的标签页 {tab_id}"
        else:
            detail = "尚未创建/复用标签页"
        fail("CAPTURE", 4, f"win_ws3.ps1 超时（{seconds}s）；{detail}")
    if r["rc"] != 0:
        fail("CAPTURE", 4, f"win_ws3.ps1 失败（rc={r['rc']}）：{_tail(r)}")
    frames_path = Path(frames_wsl)
    if not frames_path.is_file():
        fail("CAPTURE", 4, f"win_ws3.ps1 没有生成帧文件：{frames_wsl}；stdout={r['stdout'][:300]!r}")
    try:
        raw = frames_path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            frames = []
        else:
            frames = json.loads(raw)
            if isinstance(frames, dict):
                frames = [frames]
            if not isinstance(frames, list):
                raise ValueError("帧 JSON 不是列表")
            frames = [x for x in frames if isinstance(x, dict) and isinstance(x.get("data"), str)]
    except Exception as e:  # noqa: BLE001
        fail("CAPTURE", 4, f"读取帧文件失败：{e}")
    if not frames:
        hint = ""
        if reused:
            hint = ("；本次复用了已有的 game 标签页，若它卡在「登入中」/未加载，"
                    "先在 Edge 里让大厅页正常显示后再重试")
        fail(
            "CAPTURE", 4,
            f"抓到的 WebSocket 帧为 0（页面未登录/未加载/牌谱未找到？{hint}）；"
            f"stdout 末尾：{r['stdout'][-300:].strip()}",
        )
    return frames, tab_id


def load_frames(path: str) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        fail("INPUT", 6, f"帧文件不存在：{path}")
    try:
        raw = p.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return []
        d = json.loads(raw)
    except Exception as e:  # noqa: BLE001
        fail("INPUT", 6, f"帧文件不是有效 JSON：{e}")
    if isinstance(d, dict):
        d = [d]
    if not isinstance(d, list):
        fail("INPUT", 6, "帧文件必须是 JSON 列表（或单个帧对象）")
    return [x for x in d if isinstance(x, dict) and isinstance(x.get("data"), str)]


def _frame_len(x: dict) -> int:
    try:
        return int(x.get("len"))
    except (TypeError, ValueError):
        return len(str(x.get("data") or ""))


def decode_best_frame(frames: list[dict], expected_uuid: str | None = None) -> tuple[dict, int]:
    """按 len 从大到小尝试解码，取第一个 uuid 匹配且有 actions 的帧。"""
    if not frames:
        fail("DECODE", 5, "没有帧可解码")
    order = sorted(range(len(frames)), key=lambda i: _frame_len(frames[i]), reverse=True)
    errors: list[str] = []
    for idx in order[:20]:
        try:
            doc = decode_frame(frames[idx]["data"])
        except Exception as e:  # noqa: BLE001
            errors.append(f"#{idx}: {type(e).__name__}: {str(e)[:80]}")
            continue
        head = doc.get("head") if isinstance(doc, dict) else None
        data = doc.get("data") if isinstance(doc, dict) else None
        inner = data.get("data") if isinstance(data, dict) else None
        actions = inner.get("actions") if isinstance(inner, dict) else None
        got = str((head or {}).get("uuid") or "").lower()
        if expected_uuid:
            try:
                got_norm = normalize_uuid(got)
            except FetchError:
                got_norm = got
            if got_norm != expected_uuid:
                errors.append(f"#{idx}: uuid={got or '?'} 与期望 {expected_uuid} 不符")
                continue
        if not actions:
            errors.append(f"#{idx}: actions 为空")
            continue
        return doc, idx
    detail = "; ".join(errors[:5]) if errors else "无可用帧"
    fail("DECODE", 5, f"没有可解码的牌谱帧（尝试了前 {min(20, len(order))} 大帧）：{detail}")


def write_atomic_600(path: Path, doc: dict) -> int:
    """原子写入 JSON，文件权限 600；返回字节数。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, ensure_ascii=False, indent=1)
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
        return path.stat().st_size
    except OSError as e:
        fail("IO", 7, f"写牌谱失败（{path}）：{e}")


def _load_doc_uuid(doc: dict) -> str:
    head = doc.get("head") if isinstance(doc, dict) else None
    raw = (head or {}).get("uuid")
    if not raw:
        fail("DECODE", 5, "牌谱 head 里没有 uuid")
    try:
        return normalize_uuid(str(raw))
    except FetchError:
        fail("DECODE", 5, f"牌谱 head.uuid 格式不对：{raw!r}")


def _write_success(doc: dict, out: Path, frame_idx: int, n_frames: int) -> int:
    try:
        acts = doc["data"]["data"]["actions"]
    except Exception:  # noqa: BLE001
        acts = []
    size = write_atomic_600(out, doc)
    uuid = (doc.get("head") or {}).get("uuid") or "?"
    print(
        f"SAVED uuid={uuid} actions={len(acts)} bytes={size} frames={n_frames} "
        f"frame={frame_idx} out={out}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="通过 9222 小号 Edge 抓取雀魂官方分享链接的原始牌谱 JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("paipu", nargs="?", help="牌谱 UUID 或官方分享 URL（--check/--frames-json 时可省略）")
    ap.add_argument("--out", default="", help="输出路径（默认 tools/advisor/data/paipu/<uuid>.json）")
    ap.add_argument("--check", action="store_true", help="只检查 9222 页面和账号，不打开牌谱 tab")
    ap.add_argument("--frames-json", default="", metavar="FILE",
                    help="离线解码已有帧 JSON（不访问 9222），用于排障/测试")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MAJSOUL_CDP_PORT", "9222")),
                    help="Edge 远程调试端口（默认 9222，或环境变量 MAJSOUL_CDP_PORT）")
    ap.add_argument("--seconds", type=int, default=60,
                    help="导航到牌谱页（优先复用已有 game 标签页，没有才新建）后抓 "
                         "WebSocket 帧的时长（默认 60s）")
    ap.add_argument("--expected-account-id", default="",
                    help="期望小号在 localStorage.webgl_crash_user_v1 的值（默认 121709，"
                         "或环境变量 EXPECTED_ALT_ACCOUNT_ID）")
    ap.add_argument("--expected-profile", default="",
                    help="9222 监听进程必须带的 --user-data-dir（默认 "
                         "C:\\Users\\<WIN_USER>\\dsh_edge_prof，或环境变量 EXPECTED_EDGE_PROFILE）")
    ap.add_argument("--ps-exe", default="", help="PowerShell 路径（默认 PS_EXE 或 WSL 下的 Windows PowerShell 绝对路径）")
    ap.add_argument("--ws-ps1", default="", help="win_ws3.ps1 的 Windows 路径（默认 %%TEMP%%\\win_ws3.ps1）")
    ap.add_argument("--cdp-ps1", default="", help="win_cdp.ps1 的 Windows 路径（默认 %%TEMP%%\\win_cdp.ps1）")
    ap.add_argument("--keep-frames", action="store_true",
                    help="保留临时帧 JSON（含牌谱内部数据，勿提交/外传）")
    a = ap.parse_args(argv)

    if a.check and a.frames_json:
        fail("INPUT", 6, "--check 与 --frames-json 不能同时使用")
    if a.seconds < 1 or a.seconds > 600:
        fail("INPUT", 6, "--seconds 必须在 1..600 之间")
    if not (1 <= a.port <= 65535):
        fail("INPUT", 6, "--port 不在 1..65535")
    expected = (a.expected_account_id or os.environ.get(
        "EXPECTED_ALT_ACCOUNT_ID", DEFAULT_EXPECTED_ALT_ACCOUNT_ID)).strip()
    if not re.fullmatch(r"\d+", expected):
        fail("INPUT", 6, f"期望账号 ID 不是数字：{expected!r}")
    if expected == MAIN_ACCOUNT_ID:
        fail("INPUT", 6, f"期望账号不能是主号 {MAIN_ACCOUNT_ID}")

    # 离线框架模式：只解码本地帧文件，不接触 Edge/PowerShell。
    if a.frames_json:
        frames = load_frames(a.frames_json)
        want = normalize_uuid(a.paipu) if a.paipu else None
        doc, idx = decode_best_frame(frames, want)
        uuid = _load_doc_uuid(doc)
        out = Path(a.out).expanduser() if a.out else DEFAULT_OUT_DIR / f"{uuid}.json"
        return _write_success(doc, out, idx, len(frames))

    win_user = os.environ.get("WIN_USER", "Guoch")
    win_temp_win = os.environ.get("WIN_TEMP", rf"C:\Users\{win_user}\AppData\Local\Temp")
    win_temp_wsl = os.environ.get("WIN_TEMP_WSL", f"/mnt/c/Users/{win_user}/AppData/Local/Temp")
    ps_exe = a.ps_exe or os.environ.get(
        "PS_EXE", "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    cdp_ps1 = a.cdp_ps1 or os.environ.get("CDP_PS1", _win_join(win_temp_win, "win_cdp.ps1"))
    ws_ps1 = a.ws_ps1 or os.environ.get("WS_PS1", _win_join(win_temp_win, "win_ws3.ps1"))
    expected_profile = (
        a.expected_profile
        or os.environ.get("EXPECTED_EDGE_PROFILE", rf"C:\Users\{win_user}\dsh_edge_prof")
    ).strip()
    if not expected_profile:
        fail("INPUT", 6, "期望的 Edge profile 路径为空")

    ensure_ps1("win_cdp.ps1", cdp_ps1, win_temp_win, win_temp_wsl)
    ensure_ps1("win_ws3.ps1", ws_ps1, win_temp_win, win_temp_wsl)

    if a.check:
        edge_pid = verify_edge_process(check_edge_profile(ps_exe, a.port), expected_profile)
        print(f"EDGE_PROFILE_OK pid={edge_pid} profile={expected_profile}", flush=True)
        info = check_account(ps_exe, cdp_ps1, a.port, 30, win_temp_win, win_temp_wsl)
        actual = verify_account(info, expected)
        print(
            f"OK account_id={actual} expected={expected} "
            f"visibility={info.get('visibility') or '?'}",
            flush=True,
        )
        if info.get("visibility") != "visible":
            print("WARN 页面 document.visibilityState 不是 visible；若持续加载失败，先让页面可见/前台", file=sys.stderr)
        return 0

    uuid = normalize_uuid(a.paipu or "")
    edge_pid = verify_edge_process(check_edge_profile(ps_exe, a.port), expected_profile)
    print(f"EDGE_PROFILE_OK pid={edge_pid} profile={expected_profile}", flush=True)
    info = check_account(ps_exe, cdp_ps1, a.port, 30, win_temp_win, win_temp_wsl)
    actual = verify_account(info, expected)
    print(
        f"ACCOUNT_OK account_id={actual} expected={expected} "
        f"visibility={info.get('visibility') or '?'}",
        flush=True,
    )
    if info.get("visibility") != "visible":
        print("WARN 页面 document.visibilityState 不是 visible；抓帧可能失败，先让页面可见/前台", file=sys.stderr)

    frames_win = _win_join(win_temp_win, f"ms_ws3_{uuid}_{os.getpid()}.json")
    frames_wsl = str(Path(win_temp_wsl) / f"ms_ws3_{uuid}_{os.getpid()}.json")
    url = f"https://game.maj-soul.com/1/?paipu={uuid}"
    tab_id = None
    state: dict = {}
    try:
        frames, tab_id = capture_frames(
            ps_exe, ws_ps1, a.port, url, a.seconds, frames_win, frames_wsl, state)
        doc, idx = decode_best_frame(frames, uuid)
        out = Path(a.out).expanduser() if a.out else DEFAULT_OUT_DIR / f"{uuid}.json"
        return _write_success(doc, out, idx, len(frames))
    finally:
        tab_id = tab_id or state.get("tab_id")
        reused = bool(state.get("tab_reused"))
        if tab_id and not reused:
            close_tab(ps_exe, a.port, tab_id)
        elif tab_id:
            print(
                f"REUSED_TAB tab={tab_id}（复用的已有 game 标签页保持打开；"
                "按技能收尾时关闭整个小号 Edge）",
                file=sys.stderr,
            )
        if a.keep_frames:
            if Path(frames_wsl).is_file():
                print(f"FRAMES_KEPT {frames_wsl}", file=sys.stderr)
        else:
            try:
                Path(frames_wsl).unlink()
            except OSError:
                pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FetchError as e:  # main() 内可能抛出的受控错误
        print(f"ERROR {e.stage}: {e}", file=sys.stderr)
        raise SystemExit(e.code)
