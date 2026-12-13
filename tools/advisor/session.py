"""会话目录管理：frames/fNNNN.png + fNNNN.json 侧车文件。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def new_session(root: str, name: str, meta: dict | None = None) -> Path:
    d = Path(root) / name
    (d / "frames").mkdir(parents=True, exist_ok=True)
    meta_path = d / "meta.json"
    if not meta_path.exists():
        payload = {"name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        payload.update(meta or {})
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def sidecar_path(session: Path, idx: int) -> Path:
    return session / "frames" / f"f{idx:04d}.json"


def image_path(session: Path, idx: int) -> Path:
    png = session / "frames" / f"f{idx:04d}.png"
    if png.exists():
        return png
    jpg = session / "frames" / f"f{idx:04d}.jpg"
    if jpg.exists():
        return jpg
    return png


def next_index(session: Path) -> int:
    idx = 0
    for p in (session / "frames").glob("f*.json"):
        try:
            idx = max(idx, int(p.stem[1:]))
        except ValueError:
            pass
    return idx + 1


def save_frame(session: Path, idx: int, image_bytes: bytes, auto: dict | None = None,
               extra: dict | None = None, ts: float | None = None) -> None:
    image_path(session, idx).write_bytes(image_bytes)
    payload = {"frame": idx, "ts": float(ts if ts is not None else time.time()),
               "auto": auto, "label": None}
    payload.update(extra or {})
    sidecar_path(session, idx).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_sidecar(session: Path, idx: int) -> dict:
    return json.loads(sidecar_path(session, idx).read_text(encoding="utf-8"))


def save_sidecar(session: Path, idx: int, payload: dict) -> None:
    sidecar_path(session, idx).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def list_frames(session: Path, only_labeled: bool = False) -> list[int]:
    out = []
    for p in sorted((session / "frames").glob("f*.json")):
        try:
            idx = int(p.stem[1:])
        except ValueError:
            continue
        if only_labeled:
            try:
                if not load_sidecar(session, idx).get("label"):
                    continue
            except json.JSONDecodeError:
                continue
        out.append(idx)
    return out


def load_meta(session: Path) -> dict:
    p = session / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
