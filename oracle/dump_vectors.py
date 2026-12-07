#!/usr/bin/env python3
"""把 mjai 对局日志回放成 C 侧可读的 golden 向量。

设计要点：obs 很大（1012×34×f32 = 137632 B），所以常规记录只存
sha256(obs)；另存少量完整 obs 供调试。产物格式见 FORMAT.md。

用法:
  python3 dump_vectors.py --logs DIR --out DIR [--per-game 64] [--debug-obs 24]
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

MAGIC = b"MCGV"
VERSION = 1
OBS_VERSION = 4
OBS_H, OBS_W = 1012, 34
ACTION_SPACE = 46
CANS_FIELDS = [
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
    "can_daiminkan", "can_kakan", "can_ankan", "can_riichi",
    "can_tsumo_agari", "can_ron_agari", "can_ryukyoku",
]
# 哈希记录：game ev seat flags cans[12] target mask[46] sha256[32]
HASH_FMT = "<IIBB12sB46s32s"
HASH_SIZE = struct.calcsize(HASH_FMT)
# 调试记录：rec_index 指向哈希记录序号 + 完整 obs
DEBUG_HDR = "<I"
# 牌山记录：nonce key kyoku honba pad[2] wall[136]
WALL_FMT = "<QQBB2x136s"
WALL_SIZE = struct.calcsize(WALL_FMT)
BAKAZE = {"E": 0, "S": 1, "W": 2, "N": 3}


def parse_log(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def cans_tuple(cans):
    return tuple(int(getattr(cans, f)) for f in CANS_FIELDS)


def encode(ps, seat, at_kan_select):
    obs, mask = ps[seat].encode_obs(OBS_VERSION, at_kan_select)
    obs = np.ascontiguousarray(obs, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    assert obs.shape == (OBS_H, OBS_W) and mask.shape == (ACTION_SPACE,)
    return obs, mask


def deal_info(events, nonce, key):
    games, cur = [], None
    for ev in events:
        t = ev["type"]
        if t == "start_kyoku":
            cur = {
                "bakaze": ev["bakaze"], "kyoku": ev["kyoku"], "honba": ev["honba"],
                "oya": ev["oya"], "dora_marker": ev["dora_marker"],
                "tehais": ev["tehais"], "tsumos": [], "doras": [],
            }
            games.append(cur)
        elif cur is not None and t == "tsumo":
            cur["tsumos"].append({"actor": ev["actor"], "pai": ev["pai"]})
        elif cur is not None and t == "dora":
            cur["doras"].append(ev["dora_marker"])
    return {"nonce": nonce, "key": key, "kyokus": games}


def main() -> int:
    global OBS_VERSION, OBS_H, OBS_W
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-game", type=int, default=64)
    ap.add_argument("--debug-obs", type=int, default=24)
    ap.add_argument("--zero-row", type=int, default=-1,
                    help="把该行置零后再算 sha（用于排除已知缺口行）")
    ap.add_argument("--obs-version", type=int, default=OBS_VERSION,
                    help="观测版本 1..4（默认 4）；决定 obs 维度与张量内容")
    args = ap.parse_args()

    OBS_VERSION = args.obs_version
    OBS_H = {1: 938, 2: 942, 3: 934, 4: 1012}[OBS_VERSION]
    OBS_W = 34

    os.makedirs(args.out, exist_ok=True)
    names = sorted(n for n in os.listdir(args.logs) if n.endswith(".json.gz"))
    if not names:
        print("no logs", file=sys.stderr)
        return 1

    hash_f = open(os.path.join(args.out, "hashes.bin"), "wb")
    dbg_f = open(os.path.join(args.out, "obs_debug.bin"), "wb")
    hash_f.write(struct.pack("<4sIII", MAGIC, VERSION, OBS_H * OBS_W, ACTION_SPACE))
    dbg_f.write(struct.pack("<4sII", b"MCDB", 1, 0))  # count 先占位
    wall_f = open(os.path.join(args.out, "walls.bin"), "wb")
    wall_f.write(struct.pack("<4sII", b"MCWA", 1, 0))  # count 先占位
    n_wall = 0

    n_rec = 0
    n_dbg = 0
    deals = []
    idx_lines = [
        f"# MCGV v{VERSION} obs={OBS_H}x{OBS_W} action={ACTION_SPACE} "
        f"hash_size={HASH_SIZE}",
        "# HASH game ev seat flags cans[13] target mask[46] sha256",
    ]

    for game_idx, name in enumerate(names):
        events = parse_log(os.path.join(args.logs, name))
        seed = next((e.get("seed") for e in events if e["type"] == "start_game"), None)
        nonce, key = (seed if seed else (0, 0))

        # 第一遍：找出所有「有 seat 能行动」的事件（决策点）
        ps = [libriichi.state.PlayerState(s) for s in range(4)]
        cand = []
        for i, ev in enumerate(events):
            if ev["type"] in ("start_game", "end_game"):
                continue
            any_can = False
            for s in range(4):
                c = ps[s].update(json.dumps(ev))
                if any(cans_tuple(c)):
                    any_can = True
            if any_can:
                cand.append(i)
        if len(cand) > args.per_game:
            step = len(cand) / args.per_game
            chosen = sorted({cand[min(len(cand) - 1, int(k * step))] for k in range(args.per_game)})
        else:
            chosen = cand
        chosen_set = set(chosen)

        # 第二遍：在决策点上编码
        ps = [libriichi.state.PlayerState(s) for s in range(4)]
        for i, ev in enumerate(events):
            if ev["type"] in ("start_game", "end_game"):
                continue
            for s in range(4):
                ps[s].update(json.dumps(ev))
            if i not in chosen_set:
                continue
            for s in range(4):
                cans = ps[s].last_cans
                ct = cans_tuple(cans)
                can_kan = cans.can_ankan or cans.can_kakan
                for flags, kan in ((0, False),) + (((1, True),) if can_kan else ()):
                    obs, mask = encode(ps, s, kan)
                    if args.zero_row >= 0:
                        obs = obs.copy()
                        obs[args.zero_row, :] = 0.0
                    digest = hashlib.sha256(obs.tobytes()).digest()
                    hash_f.write(struct.pack(
                        HASH_FMT, game_idx, i, s, flags,
                        bytes(ct), int(cans.target_actor),
                        bytes([1 if x else 0 for x in mask]),
                        digest,
                    ))
                    if n_dbg < args.debug_obs:
                        dbg_f.write(struct.pack(DEBUG_HDR, n_rec))
                        dbg_f.write(obs.tobytes())
                        n_dbg += 1
                    idx_lines.append(
                        f"HASH game={game_idx} ev={i} seat={s} flags={flags} "
                        f"type={ev['type']} cans={''.join(map(str, ct))} "
                        f"target={int(cans.target_actor)}")
                    n_rec += 1
        deal = deal_info(events, nonce, key)
        for ky in deal["kyokus"]:
            k = BAKAZE[ky["bakaze"]] * 4 + ky["kyoku"] - 1
            w = bytes(libriichi.oracle_wall(nonce, key, k, ky["honba"]))
            assert len(w) == 136
            wall_f.write(struct.pack(WALL_FMT, nonce, key, k, ky["honba"], w))
            n_wall += 1
        deals.append({"game": game_idx, "log": name, **deal})
        idx_lines.append(f"GAME {game_idx} nonce={nonce} key={key} log={name}")

    hash_f.close()
    dbg_f.seek(0)
    dbg_f.write(struct.pack("<4sII", b"MCDB", 1, n_dbg))
    dbg_f.close()
    wall_f.seek(0)
    wall_f.write(struct.pack("<4sII", b"MCWA", 1, n_wall))
    wall_f.close()
    with open(os.path.join(args.out, "index.txt"), "w") as f:
        f.write("\n".join(idx_lines) + "\n")
    with open(os.path.join(args.out, "deals.json"), "w") as f:
        json.dump(deals, f, indent=1)
    print(f"games={len(names)} records={n_rec} debug_obs={n_dbg} hash_size={HASH_SIZE} "
          f"walls={n_wall} wall_size={WALL_SIZE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
