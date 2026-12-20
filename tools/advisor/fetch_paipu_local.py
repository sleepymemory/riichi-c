#!/usr/bin/env python3
"""从本机雀魂保存的登录信息拉取原始牌谱 JSON（head + data.actions）。

2026-12-20 实测可行的路径：
  1. `read_ms_creds.ps1` 从 Windows 注册表读取本机雀魂登录信息，stdout 输出 base64 JSON；
  2. 本脚本把该 JSON 从 stdin 读入内存，用 Majsoul-Mortal-Analyzer 的
     `mortal/tensoul_fetcher.py`（LocalFetcher -> MajsoulPaipuDownloader）登录并
     fetchGameRecord；
  3. monkeypatch `_handle_game_record` 捕获原始 `ResGameRecord`，把 proto 转成
     原始牌谱格式（与浏览器导出同构），原子写到
     `tools/advisor/data/paipu/<uuid>.json`（权限 600）。

官方分享链接里只有 UUID，直接 HTTP 取 `.../<uuid>.json` 是 404；匿名服务只给
Tenhou6（没有原始动作时间戳，不能喂 compare_live）。所以必须走本机登录信息。

用法（在仓库根执行；stdin 必须来自 read_ms_creds.ps1，不要打印/记录其输出）：

  /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile \
    -ExecutionPolicy Bypass -File 'C:\\Users\\Guoch\\AppData\\Local\\Temp\\read_ms_creds.ps1' \
    | /home/process/repo/Mortal/miniconda3/bin/python3 -u tools/advisor/fetch_paipu_local.py \
        '261220-6e403e1f-efe7-402a-96e2-5273c9e6dd33'

位置参数也接受完整分享 URL（会剥掉 `_a220048440` 这类后缀）。
依赖默认放在 /tmp，可用环境变量 MAJSOUL_TENSOUL_DIR / MAJSOUL_MS_API_DIR /
MAJSOUL_MS_DEPS_DIR 或同名 --*-dir 参数覆盖；重建方法见
`/home/process/dsh_Workspace/.dsh/skills/majsoul-session/SKILL.md`。
`--check-deps` 只检查依赖能否导入。

安全：账号/密码只在内存里，不打印、不写盘；输出文件不含凭据，但牌谱本身是内部
数据，已 gitignore，不要提交。
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = HERE / "data" / "paipu"

UUID_RE = re.compile(
    r"^\d{6}-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def normalize_uuid(text: str) -> str:
    """接受裸 UUID 或官方分享 URL，返回标准 UUID。"""
    value = text.strip()
    if "paipu=" in value:
        value = value.split("paipu=", 1)[1]
        value = re.split(r"[&#]", value, maxsplit=1)[0]
    # 分享链接常带 _a220048440 之类的标记；UUID 本身不含下划线。
    value = value.split("_", 1)[0]
    if not UUID_RE.match(value):
        raise ValueError(
            "UUID 格式不对（应为 YYMMDD-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx）；"
            "分享链接只取 paipu= 到 _ 或 & 之前的部分。"
        )
    return value


def setup_path(dirs: list[Path]) -> None:
    chosen: list[str] = []
    for d in dirs:
        s = str(d)
        if d.is_dir() and s not in chosen:
            chosen.append(s)
    sys.path[0:0] = chosen


def load_modules(tensoul_dir: Path, ms_api_dir: Path, ms_deps_dir: Path):
    """导入 tensoul_fetcher 与 ms.protocol_pb2；失败抛 ImportError。"""
    setup_path([tensoul_dir, ms_api_dir, ms_deps_dir])
    import tensoul_fetcher as tf  # noqa: PLC0415
    import ms.protocol_pb2 as pb  # noqa: PLC0415

    return tf, pb


def read_creds(stream) -> tuple[str, str]:
    """从 stdin（read_ms_creds.ps1 的 base64 JSON）读取账号密码。"""
    raw_bytes = stream.read()
    try:
        raw = json.loads(raw_bytes.decode("utf-8-sig"))
    except Exception:  # noqa: BLE001
        raise ValueError(
            "stdin 不是有效 JSON；应通过管道传入 read_ms_creds.ps1 的输出"
        ) from None
    if not isinstance(raw, dict):
        raise ValueError("凭据 JSON 结构不对")
    a_b64 = raw.get("account")
    p_b64 = raw.get("password")
    if not isinstance(a_b64, str) or not isinstance(p_b64, str):
        raise ValueError("凭据 JSON 缺少 account/password")
    try:
        account = base64.b64decode(a_b64).decode("utf-8")
        password = base64.b64decode(p_b64).decode("utf-8")
    except Exception:  # noqa: BLE001
        raise ValueError("account/password 不是有效的 base64/UTF-8") from None
    if not account or not password:
        raise ValueError("凭据为空：确认本机雀魂已保存登录信息")
    return account, password


def build_doc(r, pb) -> dict:
    """把 ResGameRecord 转成原始牌谱 dict（head + data.actions）。"""
    from google.protobuf.json_format import MessageToDict  # noqa: PLC0415

    def obj(msg) -> dict:
        return MessageToDict(msg, preserving_proto_field_name=True)

    # r.data 外层是 Wrapper，里面才是 GameDetailRecords（之前多解一层导致 actions=0）。
    w = pb.Wrapper()
    w.ParseFromString(r.data)
    g = pb.GameDetailRecords()
    g.ParseFromString(w.data)

    actions = []
    for a in g.actions:
        e: dict = {"passed": int(a.passed), "type": int(a.type)}
        if a.type == 1:
            rw = pb.Wrapper()
            rw.ParseFromString(a.result)
            name = rw.name.rsplit(".", 1)[-1]
            cls = getattr(pb, name)
            m = cls()
            m.ParseFromString(rw.data)
            e["result"] = {"name": name, "data": obj(m)}
        elif a.type == 2:
            e["user_input"] = obj(a.user_input)
        elif a.type == 3:
            e["user_event"] = obj(a.user_event)
        elif a.type == 4:
            e["game_event"] = int(a.game_event)
        actions.append(e)

    return {
        "head": obj(r.head),
        "data": {
            "name": "GameDetailRecords",
            "data": {
                "version": g.version,
                "records": [],
                "actions": actions,
            },
        },
    }


def write_atomic_600(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


async def fetch_one(tf, pb, game_uuid: str, account: str, password: str,
                    out: Path) -> int:
    """登录并抓取一个牌谱；返回进程退出码。"""
    captured: dict = {}

    def handle(self, response):
        captured["res"] = response
        return {"_captured": True}

    tf.MajsoulPaipuDownloader._handle_game_record = handle
    fetcher = tf.LocalFetcher()
    try:
        await fetcher.fetch(game_uuid, account, password)
    except tf.TensoulFetchError as e:
        # 151 客户端版本被拒、540 拉取次数受限、1203 不存在、1204 条件不足……
        print("FETCH_ERROR", e.stage, "code", e.code, str(e)[:300], flush=True)
        return 2
    except Exception as e:  # noqa: BLE001
        print("FETCH_EXC", type(e).__name__, str(e)[:300], flush=True)
        return 3

    res = captured.get("res")
    if res is None:
        print("NO_RECORD_CAPTURED", flush=True)
        return 4
    doc = build_doc(res, pb)
    acts = doc["data"]["data"]["actions"]
    write_atomic_600(out, doc)
    print(
        "SAVED", "uuid", doc["head"].get("uuid"), "actions", len(acts),
        "bytes", out.stat().st_size, "out", out, flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="用本机雀魂登录信息拉取原始牌谱 JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe "
            "-NoProfile -ExecutionPolicy Bypass \\\n"
            "    -File 'C:\\Users\\Guoch\\AppData\\Local\\Temp\\read_ms_creds.ps1' \\\n"
            "    | /home/process/repo/Mortal/miniconda3/bin/python3 -u "
            "tools/advisor/fetch_paipu_local.py <uuid或分享URL>\n"
        ),
    )
    ap.add_argument("uuid", nargs="?", help="牌谱 UUID 或官方分享 URL")
    ap.add_argument(
        "--out", default="",
        help="输出路径（默认 tools/advisor/data/paipu/<uuid>.json）",
    )
    ap.add_argument(
        "--tensoul-dir",
        default=os.environ.get("MAJSOUL_TENSOUL_DIR", "/tmp/mma/mortal"),
        help="含 tensoul_fetcher.py 的目录（默认 /tmp/mma/mortal）",
    )
    ap.add_argument(
        "--ms-api-dir",
        default=os.environ.get("MAJSOUL_MS_API_DIR", "/tmp/ms_api"),
        help="mahjong_soul_api 源码目录（默认 /tmp/ms_api）",
    )
    ap.add_argument(
        "--ms-deps-dir",
        default=os.environ.get("MAJSOUL_MS_DEPS_DIR", "/tmp/ms_deps"),
        help="pip --target 依赖目录（默认 /tmp/ms_deps）",
    )
    ap.add_argument(
        "--check-deps", action="store_true",
        help="只检查依赖能否导入；不读进程 stdin、不联网、不需要 uuid",
    )
    a = ap.parse_args(argv)

    norm_uuid = None
    if a.uuid:
        try:
            norm_uuid = normalize_uuid(a.uuid)
        except ValueError as exc:
            print("INPUT_ERROR", exc, file=sys.stderr)
            return 6
    elif not a.check_deps:
        print("INPUT_ERROR 需要 uuid（或加 --check-deps 只检查依赖）", file=sys.stderr)
        return 6

    try:
        tf, pb = load_modules(
            Path(a.tensoul_dir), Path(a.ms_api_dir), Path(a.ms_deps_dir)
        )
    except ImportError as exc:
        print(f"MISSING_DEPS: {exc}", file=sys.stderr)
        print(
            "需要 tensoul_fetcher.py、ms/protocol_pb2.py 以及 tensoul/aiohttp/"
            "websockets/protobuf/UnityPy。\n"
            "默认目录：/tmp/mma/mortal、/tmp/ms_api、/tmp/ms_deps；重建步骤见 "
            "/home/process/dsh_Workspace/.dsh/skills/majsoul-session/SKILL.md 的"
            "“重建 /tmp 依赖”。\n"
            "也可用 --tensoul-dir/--ms-api-dir/--ms-deps-dir 或环境变量 "
            "MAJSOUL_TENSOUL_DIR/MAJSOUL_MS_API_DIR/MAJSOUL_MS_DEPS_DIR 指定。",
            file=sys.stderr,
        )
        return 5

    if a.check_deps:
        print(
            "DEPS_OK", "tensoul_fetcher", Path(tf.__file__).resolve(),
            "ms", Path(pb.__file__).resolve(),
        )
        return 0

    try:
        account, password = read_creds(sys.stdin.buffer)
    except ValueError as exc:
        print("CREDS_ERROR", exc, file=sys.stderr)
        return 6

    out = Path(a.out) if a.out else DEFAULT_OUT_DIR / f"{norm_uuid}.json"
    return asyncio.run(fetch_one(tf, pb, norm_uuid, account, password, out))


if __name__ == "__main__":
    sys.exit(main())
