"""快照对拍：真实牌谱里，自摸后的打牌决策点

对每个 tsumo 事件：
  原 ps --to_snapshot--> snap --from_snapshot--> ps2
  比较 encode(ps) 与 encode(ps2) 的 obs / mask / cans。
这是验证 rp_ps_from_snapshot 的最小测试（普通摸牌打牌状态）。
"""
from __future__ import annotations

import argparse
import ctypes as C
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.advisor.bridge import Cans, Engine, Snapshot  # noqa: E402


def encode(eng: Engine, ps, at_kan=0):
    n = eng.obs_h * eng.obs_w
    buf = (C.c_float * n)()
    mask = (C.c_uint8 * 46)()
    rc = eng.lib.rp_ps_encode(ps, at_kan, buf, mask)
    if rc != 0:
        raise RuntimeError(f"encode rc={rc}: {eng.err()}")
    return np.ctypeslib.as_array(buf).reshape(eng.obs_h, eng.obs_w).copy(), bytes(mask)


def run_log(eng: Engine, path: Path, limit: int, verbose: bool) -> tuple[int, int, int]:
    ps = [eng.new_ps(i) for i in range(4)]
    checked = mismatched = 0
    first = None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for ln, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                cans = [eng.update(p, line.encode()) for p in ps]
                if ev.get("type") != "tsumo":
                    continue
                seat = int(ev["actor"])
                snap = Snapshot()
                rc = eng.lib.rp_ps_to_snapshot(ps[seat], C.byref(snap))
                if rc != 0:
                    raise RuntimeError(f"to_snapshot rc={rc}: {eng.err()}")
                ps2 = eng.new_ps(seat)
                try:
                    c2 = Cans()
                    rc = eng.lib.rp_ps_from_snapshot(ps2, C.byref(snap), C.byref(c2))
                    if rc != 0:
                        raise RuntimeError(f"from_snapshot rc={rc}: {eng.err()}")
                    o1, m1 = encode(eng, ps[seat], 0)
                    o2, m2 = encode(eng, ps2, 0)
                finally:
                    eng.lib.rp_ps_free(ps2)
                checked += 1
                d = o1 - o2
                ca = [getattr(cans[seat], f[0]) for f in Cans._fields_]
                cb = [getattr(c2, f[0]) for f in Cans._fields_]
                if ca[0]:          # 打牌状态下原 ps 的 target_actor 是上一事件残留，忽略
                    ca[12] = cb[12]
                snap2 = Snapshot()
                eng.lib.rp_ps_to_snapshot(ps[seat], C.byref(snap2))
                check_mask = (snap2.last_tsumo != 0xff) or (snap2.last_discard != 0xff)
                if np.any(d != 0) or (check_mask and (m1 != m2 or ca != cb)):
                    mismatched += 1
                    if first is None:
                        rows, cols = np.nonzero(d)
                        first = (path.name, ln, seat, len(rows),
                                 int(rows[0]) if len(rows) else -1,
                                 int(cols[0]) if len(cols) else -1,
                                 float(np.abs(d).max()),
                                 m1.hex(), m2.hex(),
                                 ca, cb)
                if checked >= limit:
                    break
    finally:
        for p in ps:
            eng.lib.rp_ps_free(p)
    print(f"{path.name}: checked={checked} mismatched={mismatched}")
    if first:
        print("  first:", first)
    return checked, mismatched, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default="build/librp.so")
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()
    eng = Engine(args.so, args.version)
    try:
        for p in args.logs:
            run_log(eng, Path(p), args.limit, args.verbose)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
