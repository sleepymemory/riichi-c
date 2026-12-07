#!/usr/bin/env python3
"""用 ctypes 绑定回放向量语料，和 Rust 导出的黄金向量逐条比对。

覆盖：cans（12 个 bool + target）、mask（46 位）、obs（sha256，可选）。
"""

import hashlib
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mortal_c import MortalC  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CANS_FIELDS = [
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
    "can_daiminkan", "can_kakan", "can_ankan", "can_riichi",
    "can_tsumo_agari", "can_ron_agari", "can_ryukyoku",
]


def read_hashes(path):
    recs = {}
    with open(path, "rb") as f:
        magic, ver, obs_len, action_space = struct.unpack("<4sIII", f.read(16))
        assert magic == b"MCGV" and ver == 1, (magic, ver)
        data = f.read()
    n = len(data) // 101
    for i in range(n):
        game, ev, seat, flags, cans, target, mask, sha = struct.unpack_from(
            "<IIBB12sB46s32s", data, i * 101
        )
        recs.setdefault((game, ev, seat, flags), (cans, target, mask, sha))
    return recs, n


def main():
    limit_games = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    version = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    vec_dir = "vectors" if version == 4 else f"vectors_v{version}"
    hashes, n_total = read_hashes(os.path.join(ROOT, vec_dir, "hashes.bin"))
    print(f"hashes: {n_total} records, {len(hashes)} keys, version={version}")

    index = {}
    with open(os.path.join(ROOT, vec_dir, "index.txt")) as f:
        for line in f:
            if not line.startswith("GAME "):
                continue
            parts = line.split()
            gid = int(parts[1])
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            index[gid] = kv
    games = sorted(g for g in index if any(k[0] == g for k in hashes))[:limit_games]
    print("games:", games)

    env = MortalC(version=version)
    bad = checked = 0
    for gid in games:
        base = index[gid]["log"]
        if base.endswith(".json.gz"):
            base = base[:-8]
        path = os.path.join(ROOT, "corpus", "raw", base + ".jsonl")
        seats = [env.player(i) for i in range(4)]
        try:
            with open(path) as f:
                for ev, (line, _) in enumerate(zip(f, range(10**9))):
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    cans_list = env.update_batch(seats, line)
                    for seat in range(4):
                        for flags in (0, 1):
                            key = (gid, ev, seat, flags)
                            if key not in hashes:
                                continue
                            want_cans, want_target, want_mask, want_sha = hashes[key]
                            got = cans_list[seat]
                            gb = bytes(getattr(got, f) for f in CANS_FIELDS)
                            checked += 1
                            if gb != want_cans or got.target_actor != want_target:
                                bad += 1
                                if bad <= 5:
                                    print("CANS diff", key, gb.hex(), want_cans.hex(),
                                          got.target_actor, want_target)
                                continue
                            obs, mask = seats[seat].encode_obs(bool(flags))
                            if mask.tobytes() != want_mask:
                                bad += 1
                                if bad <= 5:
                                    print("MASK diff", key,
                                          int.from_bytes(mask.tobytes(), "big") ^
                                          int.from_bytes(want_mask, "big"))
                            sha = hashlib.sha256(obs.tobytes()).digest()
                            if sha != want_sha:
                                bad += 1
                                if bad <= 5:
                                    print("OBS diff", key, sha.hex()[:16], want_sha.hex()[:16])
        finally:
            for s in seats:
                s.close()
    env.close()
    print(f"checked={checked} bad={bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
