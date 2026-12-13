"""把 Windows 侧 win_rec.ps1 录的目录转成 advisor 会话目录。

Windows 侧（WSL interop 启动）每秒 2 帧写：
  C:\\Users\\<user>\\dsh_sessions\\<name>\\index.txt
  C:\\Users\\<user>\\dsh_sessions\\<name>\\f00001_<epoch_ms>.jpg ...

index.txt 每行：ISO 时间  epoch_ms  w  h  文件名
本脚本在 WSL 里跑，读 /mnt/c 下的目录，转成：
  <session>/frames/f00001.jpg + f00001.json {"ts": ...}

用法：
  python3 -m tools.advisor.win_session --win-dir /mnt/c/Users/Guoch/dsh_sessions/ms-2026-12-13-1218 --name ms-2026-12-13-1218
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from tools.advisor import session


def parse_index(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 5 or not parts[1].isdigit():
            continue
        iso, ms, w, h, fname = parts
        rows.append({"iso": iso, "ms": int(ms), "w": int(w), "h": int(h), "file": fname})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win-dir", required=True, help="Windows 录制目录（WSL 路径，如 /mnt/c/...）")
    ap.add_argument("--root", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--name", default="", help="会话名，默认取 Windows 目录名")
    ap.add_argument("--offset", type=float, default=0.0, help="时间戳偏移秒（一般 0，对齐会吸收）")
    ap.add_argument("--every", type=int, default=1, help="每 N 帧取 1 帧")
    ap.add_argument("--limit", type=int, default=0, help="只转前 N 帧（调试）")
    args = ap.parse_args(argv)

    src = Path(args.win_dir)
    index = src / "index.txt"
    if not index.exists():
        print(f"找不到 {index}", file=sys.stderr)
        return 2
    rows = parse_index(index)
    if not rows:
        print("index.txt 里没有有效行", file=sys.stderr)
        return 2
    name = args.name or src.name
    sess = session.new_session(args.root, name, {
        "mode": "win-printwindow", "source": str(src), "every": args.every,
    })
    n = 0
    for r in rows[:: max(1, args.every)]:
        f = src / r["file"]
        if not f.exists():
            continue
        if args.limit and n >= args.limit:
            break
        n += 1
        dst = sess / "frames" / f"f{n:04d}.jpg"
        shutil.copyfile(f, dst)
        payload = {
            "frame": n, "ts": r["ms"] / 1000.0 + args.offset,
            "auto": None, "label": None,
            "w": r["w"], "h": r["h"], "src": r["file"], "iso": r["iso"],
        }
        session.save_sidecar(sess, n, payload)
    print(f"[win_session] {sess}  {n} 帧")
    return 0


if __name__ == "__main__":
    sys.exit(main())
