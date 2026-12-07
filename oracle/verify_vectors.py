#!/usr/bin/env python3
"""校验 golden 向量自身的一致性（独立于 dump 的第二遍实现）。

  - 文件结构 / 记录数是否与文件大小自洽
  - obs_debug.bin 的每条 obs 是否与 hashes.bin 对应记录的 sha256 一致
  - 抽样若干局，从 corpus/logs 重放并重算，逐字段比对

用法:
  python3 verify_vectors.py --vectors vectors --logs corpus/logs [--replay-games 4]
"""
import argparse
import gzip
import hashlib
import json
import os
import struct
import sys

import numpy as np

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")

if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit(
        "MORTAL_SRC is not set to a Mortal checkout; "
        "export MORTAL_SRC=/path/to/Mortal (see README)"
    )
sys.path.insert(0, os.path.join(MORTAL_SRC, "target", "release"))
import libriichi  # noqa: E402

OBS_H, OBS_W = 1012, 34
OBS_N = OBS_H * OBS_W
HASH_FMT = "<IIBB12sB46s32s"
HASH_SIZE = struct.calcsize(HASH_FMT)
CANS_FIELDS = [
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
    "can_daiminkan", "can_kakan", "can_ankan", "can_riichi",
    "can_tsumo_agari", "can_ron_agari", "can_ryukyoku",
]


def load_hashes(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, ver, obs_n, act = struct.unpack_from("<4sIII", data, 0)
    assert magic == b"MCGV" and ver == 1 and obs_n == OBS_N and act == 46, (magic, ver, obs_n, act)
    body = data[16:]
    assert len(body) % HASH_SIZE == 0, (len(body), HASH_SIZE)
    recs = []
    for off in range(0, len(body), HASH_SIZE):
        recs.append(struct.unpack_from(HASH_FMT, body, off))
    return recs


def check_debug(vec_dir, recs):
    path = os.path.join(vec_dir, "obs_debug.bin")
    with open(path, "rb") as f:
        raw = f.read()
    magic, ver, count = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"MCDB" and ver == 1
    rec_bytes = 4 + OBS_N * 4
    assert len(raw) == 12 + count * rec_bytes, (len(raw), count, rec_bytes)
    bad = 0
    for k in range(count):
        idx, = struct.unpack_from("<I", raw, 12 + k * rec_bytes)
        obs = np.frombuffer(raw, dtype="<f4", count=OBS_N,
                            offset=12 + k * rec_bytes + 4)
        digest = hashlib.sha256(np.ascontiguousarray(obs, dtype=np.float32).tobytes()).digest()
        if digest != recs[idx][7]:
            bad += 1
            print(f"  DEBUG MISMATCH rec={idx}")
    print(f"obs_debug: {count} checked, {bad} mismatched")
    return bad == 0


def replay_game(log_path, wanted):
    """wanted: {(ev, seat, flags): (cans_bytes, target, mask_bytes, digest)}"""
    events = [json.loads(l) for l in gzip.open(log_path, "rt") if l.strip()]
    ps = [libriichi.state.PlayerState(s) for s in range(4)]
    seen = 0
    for i, ev in enumerate(events):
        if ev["type"] in ("start_game", "end_game"):
            continue
        for s in range(4):
            ps[s].update(json.dumps(ev))
        if not any((i, s, 0) in wanted or (i, s, 1) in wanted for s in range(4)):
            continue
        for s in range(4):
            cans = ps[s].last_cans
            ct = bytes(int(getattr(cans, f)) for f in CANS_FIELDS)
            for flags in (0, 1):
                key = (i, s, flags)
                if key not in wanted:
                    continue
                want_cans, want_target, want_mask, want_digest = wanted[key]
                obs, mask = ps[s].encode_obs(4, bool(flags))
                obs = np.ascontiguousarray(obs, dtype=np.float32)
                digest = hashlib.sha256(obs.tobytes()).digest()
                assert ct == want_cans, f"cans mismatch {key}"
                assert int(cans.target_actor) == want_target, f"target mismatch {key}"
                assert bytes([1 if x else 0 for x in mask]) == want_mask, f"mask mismatch {key}"
                assert digest == want_digest, f"obs mismatch {key}"
                seen += 1
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--replay-games", type=int, default=4)
    args = ap.parse_args()

    recs = load_hashes(os.path.join(args.vectors, "hashes.bin"))
    print(f"hashes: {len(recs)} records ok")

    ok = check_debug(args.vectors, recs)

    # game -> log
    games = {}
    with open(os.path.join(args.vectors, "index.txt")) as f:
        for line in f:
            if line.startswith("GAME "):
                parts = dict(p.split("=", 1) for p in line.split()[2:])
                games[int(line.split()[1])] = parts["log"]

    # 选择覆盖记录最多的几局
    from collections import Counter
    per_game = Counter(r[0] for r in recs)
    picked = [g for g, _ in per_game.most_common(args.replay_games)]
    total = 0
    for g in picked:
        wanted = {}
        for r in recs:
            if r[0] != g:
                continue
            wanted[(r[1], r[2], r[3])] = (r[4], r[5], r[6], r[7])
        n = replay_game(os.path.join(args.logs, games[g]), wanted)
        print(f"replay game {g} ({games[g]}): {n}/{len(wanted)} records verified")
        total += n
    print(f"replay total {total} records verified")
    return 0 if ok and total else 1


if __name__ == "__main__":
    sys.exit(main())
