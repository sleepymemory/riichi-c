"""把 win_rec.ps1 的平面会话（fNNNNN_<ms>.jpg + index.txt）转成 pipeline 用的 frames/ + sidecar。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main(argv):
    src = Path(argv[1])
    dst = Path(argv[2])
    (dst / "frames").mkdir(parents=True, exist_ok=True)
    n = 0
    for line in (src / "index.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0] == "stop":
            continue
        try:
            ts_ms = int(parts[1]); w = int(parts[2]); h = int(parts[3])
        except ValueError:
            continue
        name = parts[4]
        img = src / name
        if not img.exists():
            continue
        n += 1
        idx = n
        link = dst / "frames" / f"f{idx:04d}.jpg"
        if not link.exists():
            os.symlink(img, link)
        (dst / "frames" / f"f{idx:04d}.json").write_text(json.dumps(
            {"frame": idx, "ts": ts_ms / 1000.0, "w": w, "h": h, "src": name,
             "auto": None, "label": None}, ensure_ascii=False), encoding="utf-8")
    (dst / "meta.json").write_text(json.dumps({"name": dst.name, "frames": n,
        "source": str(src)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{dst}: {n} frames")


if __name__ == "__main__":
    main(sys.argv)
