"""把一个会话里所有 label 编码成 obs.npy / mask.bin。

在能跑 librp 的机器上执行（Windows 端只负责截图和纠错）：
  python3 -m tools.advisor.embed_session tools/advisor/data/2026-12-11-a
  python3 -m tools.advisor.embed_session <sess> --version 4 --action-file actions.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.advisor import bridge, session
from tools.advisor.schema import FrameState


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", help="会话目录")
    ap.add_argument("--so", default=str(Path(__file__).resolve().parents[2] / "build" / "librp.so"))
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("--action-file", default="", help="可选：额外写一个 jsonl（帧号, 动作, 标签）")
    args = ap.parse_args(argv)

    sess = Path(args.session)
    eng = bridge.Engine(args.so, args.version)
    rows = []
    n_ok = n_skip = 0
    for idx in session.list_frames(sess, only_labeled=True):
        p = session.load_sidecar(sess, idx)
        if not p.get("label"):
            continue
        try:
            st = FrameState.from_dict(p["label"])
            obs, mask, _ = bridge.encode_state(eng, st.to_dict())
        except Exception as e:  # noqa: BLE001
            n_skip += 1
            print(f"f{idx:04d} skip: {e}", file=sys.stderr)
            continue
        import numpy as np
        base = session.sidecar_path(sess, idx)
        np.save(base.with_suffix(".obs.npy"), obs)
        base.with_suffix(".mask.bin").write_bytes(mask)
        n_ok += 1
        rows.append({"frame": idx, "action": p.get("action", ""), "label": p["label"]})
    print(f"encoded {n_ok}, skipped {n_skip}")
    if args.action_file:
        out = Path(args.action_file)
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out}")
    return 0 if n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
