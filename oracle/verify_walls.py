#!/usr/bin/env python3
"""用 libriichi.oracle_wall 复现每局每 kyoku 的牌山，并与 mjai 日志逐张核对。

校验项（per kyoku）：
  - 四家起手 13 张 == wall[0..52)
  - dora_marker == wall[56]（首张宝牌指示牌；杠后新宝牌按 dora_indicators 顺序）
  - 每次 tsumo 的牌 == 从 yama 尾部依次弹出（wall[135], wall[134], ...）
  - 每次 kakan/ankan/daiminkan 后的岭上牌 == rinshan 尾部弹出（wall[55], [54], ...）

用法:
  python3 verify_walls.py --logs corpus/logs [--games 8]
"""
import argparse
import gzip
import json
import os
import sys

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")

if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit(
        "MORTAL_SRC is not set to a Mortal checkout; "
        "export MORTAL_SRC=/path/to/Mortal (see README)"
    )
sys.path.insert(0, os.path.join(MORTAL_SRC, "target", "release"))
import libriichi  # noqa: E402

SUITS = {"m": 0, "p": 9, "s": 18}
HONORS = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
BAKAZE = {"E": 0, "S": 1, "W": 2, "N": 3}


def tile_id(s: str) -> int:
    if s[-1] == "r":
        base = int(s[0])
        return {"m": 34, "p": 35, "s": 36}[s[1]]
    if s in HONORS:
        return HONORS[s]
    return SUITS[s[1]] + int(s[0]) - 1


def check_game(path):
    events = [json.loads(l) for l in gzip.open(path, "rt") if l.strip()]
    start = next(e for e in events if e["type"] == "start_game")
    nonce, key = start["seed"]
    errs = []
    cur = None
    for ev in events:
        t = ev["type"]
        if t == "start_kyoku":
            k = BAKAZE[ev["bakaze"]] * 4 + ev["kyoku"] - 1
            w = list(libriichi.oracle_wall(nonce, key, k, ev["honba"]))
            cur = {"wall": w, "yama": 135, "rinshan": 55, "dora_i": 0, "k": k,
                   "ev": ev, "tsumo_n": 0}
            for s in range(4):
                want = [tile_id(x) for x in ev["tehais"][s]]
                got = w[s * 13:(s + 1) * 13]
                if want != got:
                    errs.append(f"k{k} seat{s} haipai {want} != {got}")
            # dora_indicators 从尾部 pop：首张 = wall[60]，之后 59、58...
            if ev["dora_marker"] and tile_id(ev["dora_marker"]) != w[60]:
                errs.append(f"k{k} dora_marker {ev['dora_marker']} != {w[60]}")
        elif t == "tsumo" and cur:
            want = tile_id(ev["pai"])
            if cur.get("rinshan_next"):
                got = cur["wall"][cur["rinshan"]]
                cur["rinshan"] -= 1
                cur.pop("rinshan_next", None)
            else:
                got = cur["wall"][cur["yama"]]
                cur["yama"] -= 1
            if want != got:
                errs.append(f"k{cur['k']} tsumo#{cur['tsumo_n']} {ev['pai']} != {got}")
            cur["tsumo_n"] += 1
        elif t in ("kakan", "ankan", "daiminkan") and cur:
            cur["rinshan_next"] = True
            cur.setdefault("kan_n", 0)
            cur["kan_n"] += 1
        elif t == "dora" and cur:
            cur["dora_i"] += 1
            want = tile_id(ev["dora_marker"])
            got = cur["wall"][60 - cur["dora_i"]]
            if want != got:
                errs.append(f"k{cur['k']} dora#{cur['dora_i']} {ev['dora_marker']} != {got}")
        elif t == "end_kyoku":
            cur = None
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--games", type=int, default=8)
    args = ap.parse_args()
    names = sorted(n for n in os.listdir(args.logs) if n.endswith(".json.gz"))[: args.games]
    total = 0
    bad = 0
    for name in names:
        errs = check_game(os.path.join(args.logs, name))
        total += 1
        if errs:
            bad += 1
            print(f"{name}: {len(errs)} errors")
            for e in errs[:5]:
                print("   ", e)
    print(f"wall check: {total} games, {bad} with errors")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
